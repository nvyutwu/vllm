# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A KV read that never finishes must not hold its request and blocks forever.

The consumer fails such a read after `kv_read_timeout` (default: the lease):
it releases the transfer, tells the producer to free the blocks, resets the
connection to that producer and reports the request failed, so
kv_load_failure_policy applies. A client abort bounds the read to
`kv_abort_read_timeout`. A transfer NIXL refuses to release keeps its blocks.
"""

import time
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.nixl import NixlConnectorMetadata
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    RemoteMeta,
    ReqMeta,
)
from vllm.v1.request import RequestStatus

from .test_nixl_connector import (
    FakeNixlConnectorWorker,
    FakeNixlWrapper,
    _kv_transfer_config,
)
from .utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
    maybe_update_block_size,
)

pytestmark = pytest.mark.cpu_test

_TIMEOUT = 120


@pytest.mark.cpu_test
class TestReadDeadline:
    @pytest.fixture(autouse=True)
    def setup(self, monkeypatch):
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker as bw
        from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend

        block_size = maybe_update_block_size(16)
        config = create_vllm_config(
            kv_connector_extra_config={"engine_ttl": 0, "kv_lease_duration": _TIMEOUT},
            block_size=block_size,
        )
        _kv_transfer_config(config).kv_buffer_device = "cpu"
        platform = SimpleNamespace(
            device_type="cpu",
            discover_numa_topology=lambda: [],
            get_nixl_memory_type=lambda: "DRAM",
            is_rocm=lambda: False,
        )
        with (
            patch.object(bw, "NixlWrapper", FakeNixlWrapper),
            patch.object(bw, "current_platform", platform),
            patch.object(bw, "get_tensor_model_parallel_rank", return_value=0),
            patch.object(bw, "get_tensor_model_parallel_world_size", return_value=1),
            patch.object(
                bw, "get_current_attn_backends", return_value=[FlashAttentionBackend]
            ),
        ):
            self.worker = FakeNixlConnectorWorker(config, "local", hand_shake_latency=0)
            self.nixl = self.worker.nixl_wrapper
            self.transport = MagicMock(wraps=self.nixl)
            self.worker.nixl_wrapper = self.transport
            monkeypatch.setattr(
                self.worker._handshake_initiation_executor,
                "submit",
                lambda *args: Future(),
            )
            self._connect("old")
            self._connect("healthy", host="other-host")
            yield
            self.worker.shutdown()

    def _connect(self, engine_id, host="localhost", port=1234):
        future = self.worker._ensure_handshake(engine_id, host, port, 1)
        assert future is not None
        self.worker.REMOTE_ENGINE_ID = engine_id
        self.nixl.REMOTE_AGENT_NAME = engine_id
        future.set_result(self.worker._nixl_handshake(host, port, 1, engine_id))

    def _request(self, engine_id="old", req_id=None, host="localhost"):
        metadata = NixlConnectorMetadata()
        metadata.reqs_to_recv[req_id or f"{engine_id}-req"] = ReqMeta(
            local_block_ids=([1],),
            local_physical_block_ids=([1],),
            tp_size=1,
            remote=RemoteMeta(([2],), host, 1234, engine_id, f"{engine_id}-prefill"),
            awaiting_kvs=True,
        )
        return metadata

    def _start(self, *metas):
        handles = []
        for meta in metas:
            before = self.transport.make_prepped_xfer.call_count
            self.worker.start_load_kv(meta)
            assert self.transport.make_prepped_xfer.call_count == before + 1
            handles.append(
                self.worker._recving_transfers[next(iter(meta.reqs_to_recv))][0]
            )
        return handles

    def _results(self):
        result = self.worker.get_transfer_results()
        self.worker._step_housekeeping()
        return result

    def _expire(self, req_id):
        assert req_id in self.worker._recv_deadlines
        self.worker._recv_deadlines[req_id] = 0.0

    def _states(self, stuck: set[int]):
        self.transport.check_xfer_state.side_effect = lambda h: (
            "PROC" if h in stuck else "DONE"
        )

    def test_read_timeout_defaults_to_lease(self):
        assert self.worker._kv_read_timeout == _TIMEOUT
        assert self.worker._kv_abort_read_timeout == 30

    def test_deadline_is_set_when_the_read_is_first_polled(self):
        (handle,) = self._start(self._request())
        self._states({handle})
        before = time.perf_counter()
        assert not self._results().finished_recving
        deadline = self.worker._recv_deadlines["old-req"]
        assert before + _TIMEOUT <= deadline <= time.perf_counter() + _TIMEOUT

    def test_stuck_read_fails_releases_notifies_and_resets_peer(self):
        stuck, healthy = self._start(
            self._request(), self._request("healthy", host="other-host")
        )
        self._states({stuck, healthy})
        assert not self._results().finished_recving

        self._expire("old-req")
        result = self._results()
        assert result.finished_recving == result.failed_recving == {"old-req"}
        self.transport.release_xfer_handle.assert_any_call(stuck)
        # The producer frees the blocks now instead of at lease expiry.
        self.transport.send_notif.assert_any_call("old", notif_msg=b"old-prefill:1")
        assert self.worker.xfer_stats.data["num_failed_transfers"] == [1]
        assert self.worker.get_block_ids_with_load_errors() == {1}
        # The broken endpoint is reset; the healthy peer and its read are not.
        self.transport.remove_remote_agent.assert_called_once_with("old")
        assert "old" not in self.worker._remote_agents
        assert "healthy" in self.worker._remote_agents
        assert "healthy-req" in self.worker._recving_transfers

        self._states(set())
        result = self._results()
        assert result.finished_recving == {"healthy-req"}
        assert not result.failed_recving
        assert not self.worker._recv_deadlines
        assert not self.worker._xfer_peers

    def test_timeout_bounds_other_reads_from_the_engine(self):
        stuck, other, healthy = self._start(
            self._request(),
            self._request(req_id="other"),
            self._request("healthy", host="other-host"),
        )
        self._states({stuck, other, healthy})
        self._results()
        self._expire("old-req")
        before = time.perf_counter()
        assert self._results().failed_recving == {"old-req"}
        after = time.perf_counter()
        # Its connection is reset once "other" drains, at most 30 s from now.
        assert before + 30 <= self.worker._recv_deadlines["other"] <= after + 30
        assert self.worker._recv_deadlines["healthy-req"] > after + 30
        assert "old" in self.worker._remote_agents
        self.transport.remove_remote_agent.assert_not_called()

        self._expire("other")
        assert self._results().failed_recving == {"other"}
        self.transport.remove_remote_agent.assert_called_once_with("old")

    def test_next_request_reconnects_after_reset(self):
        (stuck,) = self._start(self._request())
        self._states({stuck})
        self._results()
        self._expire("old-req")
        self._results()
        assert "old" not in self.worker._remote_agents
        self.transport.make_prepped_xfer.reset_mock()

        self.worker.start_load_kv(self._request(req_id="next"))
        self.transport.make_prepped_xfer.assert_not_called()
        self._connect("old")
        self._states(set())
        self.worker.start_load_kv(NixlConnectorMetadata())
        self.transport.make_prepped_xfer.assert_called_once()
        result = self._results()
        assert result.finished_recving == {"next"}
        assert not result.failed_recving

    def test_deadline_disabled(self):
        self.worker._kv_read_timeout = 0
        (stuck,) = self._start(self._request())
        self._states({stuck})
        assert not self._results().finished_recving
        assert "old-req" not in self.worker._recv_deadlines
        assert "old-req" in self.worker._recving_transfers

    def test_unreleasable_read_keeps_blocks_and_removes_agent(self):
        (stuck,) = self._start(self._request())
        self._states({stuck})
        released: list[int] = []

        def release(handle):
            if handle == stuck and not self.transport.remove_remote_agent.called:
                raise RuntimeError("NIXL_ERR_REPOST_ACTIVE")
            released.append(handle)

        self.transport.release_xfer_handle.side_effect = release
        self._results()
        self._expire("old-req")

        # Blocks a late DMA could land in are never handed back.
        result = self._results()
        assert not result.finished_recving and not result.failed_recving
        assert self.worker._recving_transfers["old-req"] == [stuck]
        self.transport.remove_remote_agent.assert_called_once_with("old")
        assert self.worker.get_block_ids_with_load_errors() == set()

        # The closed endpoint fails what was outstanding; then it is released.
        self.transport.check_xfer_state.side_effect = None
        self.transport.check_xfer_state.return_value = "ERR"
        result = self._results()
        assert result.finished_recving == result.failed_recving == {"old-req"}
        assert released == [stuck]
        # Engine cleanup does not remove the agent a second time.
        self._results()
        self.transport.remove_remote_agent.assert_called_once_with("old")
        assert "old" not in self.worker._remote_agents
        assert not self.worker._force_removed_agents

    def test_abort_bounds_the_read(self):
        (stuck,) = self._start(self._request())
        self._states({stuck})
        self._results()
        before = time.perf_counter()
        meta = NixlConnectorMetadata()
        meta.reqs_to_abort_recv = {"old-req", "unknown"}
        self.worker.start_load_kv(meta)
        deadline = self.worker._recv_deadlines["old-req"]
        assert before + 30 <= deadline <= time.perf_counter() + 30
        # Not cancelled at once: the NIC may still be serving it.
        assert not self._results().finished_recving
        self.transport.release_xfer_handle.assert_not_called()

        self._expire("old-req")
        result = self._results()
        assert result.finished_recving == result.failed_recving == {"old-req"}
        self.transport.send_notif.assert_any_call("old", notif_msg=b"old-prefill:1")

    def test_aborted_read_that_completes_is_not_failed(self):
        (handle,) = self._start(self._request())
        self._states({handle})
        self._results()
        self.worker.abort_recvs({"old-req"})
        self._states(set())
        result = self._results()
        assert result.finished_recving == {"old-req"}
        assert not result.failed_recving
        self.transport.remove_remote_agent.assert_not_called()

    def test_aborted_before_handshake_is_declined(self):
        self.worker.start_load_kv(self._request("new"))
        self.worker.abort_recvs({"new-req"})
        self._connect("new")
        self.worker.start_load_kv(NixlConnectorMetadata())
        self.transport.make_prepped_xfer.assert_not_called()
        result = self._results()
        assert result.finished_recving == result.failed_recving == {"new-req"}

    def test_failed_read_notifies_producer_once_nothing_is_in_flight(self):
        (first,) = self._start(self._request(req_id="a"))
        second = 987654321
        self.worker._recving_transfers["a"].append(second)
        self.worker._xfer_peers[second] = ("old", b"old-prefill:1")
        states = {first: "ERR", second: "PROC"}
        self.transport.check_xfer_state.side_effect = lambda h: states[h]

        assert not self._results().finished_recving
        self.transport.send_notif.assert_not_called()

        states[second] = "DONE"
        result = self._results()
        assert result.finished_recving == result.failed_recving == {"a"}
        # Only the failed transfer's notification: NIXL sent the other one.
        assert self.transport.send_notif.call_args_list == [
            call("old", notif_msg=b"old-prefill:1")
        ]


def _parked_remote_request(scheduler):
    block_size = scheduler.vllm_config.cache_config.block_size
    request = create_request(
        block_size=block_size, num_tokens=block_size * 3, do_remote_prefill=True
    )
    scheduler.add_request(request)
    scheduler_output = scheduler.schedule()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    return request, scheduler_output


def test_scheduler_tells_workers_about_aborted_reads():
    scheduler = create_scheduler(create_vllm_config())
    request, scheduler_output = _parked_remote_request(scheduler)
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    scheduler.update_from_output(scheduler_output, create_model_runner_output([]))
    meta = scheduler.schedule().kv_connector_metadata
    assert isinstance(meta, NixlConnectorMetadata)
    assert meta.reqs_to_abort_recv == {request.request_id}
    # Sent once; the blocks stay held until the workers report the read done.
    meta = scheduler.schedule().kv_connector_metadata
    assert isinstance(meta, NixlConnectorMetadata)
    assert not meta.reqs_to_abort_recv
    assert request.request_id in scheduler.requests


def test_scheduler_does_not_abort_finished_reads():
    scheduler = create_scheduler(create_vllm_config())
    request, scheduler_output = _parked_remote_request(scheduler)
    scheduler.update_from_output(
        scheduler_output,
        create_model_runner_output([], finished_recving={request.request_id}),
    )
    scheduler.schedule()
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    meta = scheduler.schedule().kv_connector_metadata
    assert isinstance(meta, NixlConnectorMetadata)
    assert not meta.reqs_to_abort_recv

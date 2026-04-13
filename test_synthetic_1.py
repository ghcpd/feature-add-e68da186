"""Synthetic regression tests: session pickling with HTTPAdapter round-trip."""

import pickle
from unittest import mock

import requests
from requests.adapters import HTTPAdapter


def _make_mock_urllib3_response(status=200, headers=None, body=b""):
    """Create a mock urllib3 response for testing."""
    resp = mock.MagicMock()
    resp.status = status
    resp.headers = headers or {}
    resp.reason = "OK"
    resp.stream.return_value = iter([body])
    resp.read.return_value = body
    resp.release_conn = mock.MagicMock()
    return resp


class TestSessionPickleRoundTrip:
    """Verify that sessions survive pickle/unpickle and can still make requests."""

    def test_pickled_session_send_does_not_raise(self):
        """A session that has been pickled and unpickled should still be
        able to send requests without AttributeError."""
        s = requests.Session()
        s = pickle.loads(pickle.dumps(s))

        adapter = s.get_adapter("http://example.com")
        mock_resp = _make_mock_urllib3_response()

        prep = requests.Request("GET", "http://example.com/test").prepare()

        with mock.patch.object(adapter, "get_connection_with_tls_context") as mock_conn:
            mock_pool = mock.MagicMock()
            mock_pool.urlopen.return_value = mock_resp
            mock_conn.return_value = mock_pool

            resp = adapter.send(prep)
            assert resp.status_code == 200

    def test_pickled_adapter_send_does_not_raise(self):
        """An HTTPAdapter that has been pickled and unpickled should still
        function correctly when send() is called."""
        adapter = HTTPAdapter()
        restored = pickle.loads(pickle.dumps(adapter))

        mock_resp = _make_mock_urllib3_response()
        prep = requests.Request("GET", "http://example.com/test").prepare()

        with mock.patch.object(restored, "get_connection_with_tls_context") as mock_conn:
            mock_pool = mock.MagicMock()
            mock_pool.urlopen.return_value = mock_resp
            mock_conn.return_value = mock_pool

            resp = restored.send(prep)
            assert resp.status_code == 200

    def test_pickled_session_full_request_cycle(self):
        """A pickled and unpickled session should complete a full request
        cycle through session.send() without errors."""
        s = requests.Session()
        s = pickle.loads(pickle.dumps(s))

        prep = requests.Request("GET", "http://example.com/api").prepare()

        mock_resp = _make_mock_urllib3_response(
            headers={"content-type": "text/plain"}
        )

        adapter = s.get_adapter("http://example.com")
        with mock.patch.object(adapter, "get_connection_with_tls_context") as mock_conn:
            mock_pool = mock.MagicMock()
            mock_pool.urlopen.return_value = mock_resp
            mock_conn.return_value = mock_pool

            resp = s.send(prep)
            assert resp.status_code == 200
            assert resp.request is prep

    def test_pickled_adapter_state_is_consistent(self):
        """When an HTTPAdapter is pickled and unpickled, all internal state
        needed for send() should be properly restored."""
        adapter = HTTPAdapter(
            pool_connections=5,
            pool_maxsize=20,
            max_retries=3,
            pool_block=True,
        )
        restored = pickle.loads(pickle.dumps(adapter))

        # Verify pool configuration survives round-trip
        assert restored._pool_connections == 5
        assert restored._pool_maxsize == 20
        assert restored._pool_block is True

        # Verify the restored adapter has a working poolmanager
        assert hasattr(restored, "poolmanager")

        # Verify the restored adapter can be used in a session
        s = requests.Session()
        s.mount("http://", restored)
        assert s.get_adapter("http://example.com") is restored

    def test_multiple_pickle_roundtrips_then_send(self):
        """Session should survive multiple pickle/unpickle cycles and
        still be able to send requests."""
        s = requests.Session()
        for _ in range(3):
            s = pickle.loads(pickle.dumps(s))

        adapter = s.get_adapter("http://example.com")
        mock_resp = _make_mock_urllib3_response()
        prep = requests.Request("GET", "http://example.com/test").prepare()

        with mock.patch.object(adapter, "get_connection_with_tls_context") as mock_conn:
            mock_pool = mock.MagicMock()
            mock_pool.urlopen.return_value = mock_resp
            mock_conn.return_value = mock_pool

            resp = adapter.send(prep)
            assert resp.status_code == 200

"""The language model's weights (src/skuld/weights.py): downloaded once into Skuld's cache and checked against their
SHA-256, a wrong file refused and not kept, no partial file left behind, a damaged copy in the cache refused, a file
given with --weights checked the same way. A small web server on this machine stands in for the GitHub release."""
import functools
import hashlib
import http.server
import threading

import pytest

from skuld import models, weights

CONTENT = b'the weights of a model made for this test\n' * 1000


def model_for(content, url = 'http://127.0.0.1:1/none.pt', name = 'test.pt'):
    return models.Model(name = 'pLM-test', weights_file = name, weights_sha256 = hashlib.sha256(content).hexdigest(), weights_url = url,
                        calibration_file = 'none', calibration_sha256 = 'none', form = 'offcal', weight = 0.3)


@pytest.fixture
def server(tmp_path, monkeypatch):
    """A web server for tmp_path/release, and Skuld's cache in tmp_path/cache; returns the folder, the list of the paths
    asked for, and the address of test.pt there."""
    root = tmp_path / 'release'
    root.mkdir()
    asked = []

    class Handler(http.server.SimpleHTTPRequestHandler):
        def do_GET(self):
            asked.append(self.path)
            super().do_GET()

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(Handler, directory = str(root)))
    threading.Thread(target = httpd.serve_forever, daemon = True).start()
    monkeypatch.setenv('SKULD_CACHE', str(tmp_path / 'cache'))
    yield root, asked, f'http://127.0.0.1:{httpd.server_address[1]}/test.pt'
    httpd.shutdown()


def cache_files(tmp_path):
    folder = tmp_path / 'cache'
    return sorted(p.name for p in folder.iterdir()) if folder.exists() else []


def test_downloaded_once(server, tmp_path):
    root, asked, url = server
    (root / 'test.pt').write_bytes(CONTENT)
    said = []
    path = weights.locate(model_for(CONTENT, url), log = said.append)
    assert path.read_bytes() == CONTENT and cache_files(tmp_path) == ['test.pt']
    assert len(asked) == 1 and 'Downloading' in said[0] and url in said[0]
    assert weights.locate(model_for(CONTENT, url), log = said.append) == path
    assert len(asked) == 1


def test_wrong_file_not_kept(server, tmp_path):
    root, _, url = server
    (root / 'test.pt').write_bytes(b'something else')
    with pytest.raises(weights.WeightsError, match = 'not the weights of pLM-test'):
        weights.locate(model_for(CONTENT, url), log = lambda m: None)
    assert cache_files(tmp_path) == []


def test_not_on_the_server(server, tmp_path):
    _, _, url = server
    with pytest.raises(weights.WeightsError, match = 'cannot download'):
        weights.locate(model_for(CONTENT, url), log = lambda m: None)
    assert cache_files(tmp_path) == []


def test_damaged_copy_in_the_cache(server, tmp_path):
    (tmp_path / 'cache').mkdir()
    (tmp_path / 'cache' / 'test.pt').write_bytes(CONTENT[:-1])
    with pytest.raises(weights.WeightsError, match = 'remove it to download it again'):
        weights.locate(model_for(CONTENT), log = lambda m: None)


def test_file_given(tmp_path):
    given = tmp_path / 'mine.pt'
    with pytest.raises(weights.WeightsError, match = 'no such file'):
        weights.locate(model_for(CONTENT), given)
    given.write_bytes(b'not these')
    with pytest.raises(weights.WeightsError, match = 'is not the weights of pLM-test'):
        weights.locate(model_for(CONTENT), given)
    given.write_bytes(CONTENT)
    assert weights.locate(model_for(CONTENT), given) == given

import pytest

from ojph import _version


@pytest.mark.parametrize('refnames, release', [
    ('HEAD -> main, tag: 0.11.4', '0.11.4'),
    ('tag: 0.11.4', '0.11.4'),
    ('tag: v0.11.4', '0.11.4'),
    ('tag: 0.8.0rc2, tag: 0.8.0', '0.8.0'),
    ('tag: nightly, tag: 0.11.4', '0.11.4'),
])
def test_version_from_git_archive(refnames, release):
    info = {'refnames': refnames, 'git_hash': '7c65ded'}
    version = _version.get_version_from_git_archive(info)
    assert _version.pep440_format(version) == release


@pytest.mark.parametrize('refnames', ['HEAD -> main', 'tag: nightly'])
def test_version_from_git_archive_without_a_version_tag(refnames):
    info = {'refnames': refnames, 'git_hash': '7c65ded'}
    version = _version.get_version_from_git_archive(info)
    assert _version.pep440_format(version) == 'unknown+g7c65ded'

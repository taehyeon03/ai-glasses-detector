"""Require recorded permission before opening evaluation videos or derivatives."""
import json
from pathlib import Path
from urllib.parse import parse_qs,urlparse

REGISTRY=Path(__file__).resolve().parents[2]/'data_manifests/video/approved_sources_20261202.json'


def identity_url(url):
    p=urlparse(url or '')
    if p.hostname in ['youtu.be','www.youtu.be']:return 'youtube:'+p.path.strip('/')
    if p.hostname in ['youtube.com','www.youtube.com','m.youtube.com']:
        return 'youtube:'+parse_qs(p.query).get('v',[''])[0]
    return (url or '').split('#')[0]


def assert_source(source,records=None,use='research_evaluation'):
    records=json.loads(REGISTRY.read_text())['records'] if records is None else records
    digest=source.get('source_video_sha256') or source.get('source_sha256')
    url=source.get('source_url') or source.get('url')
    matches=[r for r in records if (digest and r.get('source_sha256')==digest) or
             (url and url.startswith('http') and r.get('source_url') and identity_url(r['source_url'])==identity_url(url))]
    allowed=[r for r in matches if r.get('approved') is True and use in r.get('allowed_uses',[]) and r.get('evidence') and r.get('usage_basis') in ['self_recorded_user_authorized','rights_holder_permission','public_license']]
    if not allowed:
        name=source.get('case_id') or source.get('id') or url or digest or 'unknown source'
        raise ValueError(f'사용 허가가 확인되지 않은 평가 자료입니다: {name}. 승인된 원본 해시 또는 출처와 허가 근거가 필요합니다.')
    return allowed[0]


def assert_dataset(data,records=None):
    for window in data['windows']:assert_source(window,records)


def assert_picture_manifest(manifest,records=None):
    for record in manifest['records']:assert_source(record,records,use='region_analysis')

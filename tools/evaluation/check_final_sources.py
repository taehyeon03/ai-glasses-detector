"""Reject reuse of known development videos in a proposed final set."""
import argparse
import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse


def source_keys(row):
    result = set()
    if row.get('source_sha256'):
        result.add(('sha256', row['source_sha256']))
    if row.get('url'):
        parsed = urlparse(row['url'])
        host = (parsed.hostname or '').lower()
        if host in {'youtu.be', 'www.youtu.be'}:
            video = parsed.path.strip('/').split('/')[0]
        elif host in {'youtube.com', 'www.youtube.com', 'm.youtube.com'}:
            video = parse_qs(parsed.query).get('v', [''])[0]
        else:
            video = ''
        if video:
            result.add(('youtube', video))
    if row.get('id'):
        result.add(('id', row['id']))
    return result


def check_sources(data, registry):
    seen = {}
    for row in registry['records']:
        if row['role'] == 'development_only':
            for key in source_keys(row):
                seen.setdefault(key, []).append(row['id'])
    matches, unidentified = [], []
    for row in data['cases']:
        keys = source_keys(row)
        if not any(kind in {'sha256', 'youtube'} for kind, _ in keys):
            unidentified.append(row.get('id'))
        hits = sorted({source for key in keys for source in seen.get(key, [])})
        if hits:
            matches.append(dict(id=row.get('id'), matched_development_sources=hits))
    return dict(n_sources=len(data['cases']), reused_development_sources=matches,
                missing_source_identity=unidentified,
                may_proceed_to_reserved_set_review=bool(data['cases']) and not matches and not unidentified,
                scope='Source-exposure guard only. This does not confirm labels, person/product disjointness, or absence of unregistered prior exposure.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--set', required=True)
    parser.add_argument('--registry', default='data_manifests/video/evaluation_partition_20261202.json')
    args = parser.parse_args()
    result = check_sources(json.loads(Path(args.set).read_text()), json.loads(Path(args.registry).read_text()))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result['may_proceed_to_reserved_set_review'] else 1)


if __name__ == '__main__':
    main()

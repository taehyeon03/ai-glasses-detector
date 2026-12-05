"""Keep the camera-part proposals on which OWLv2 and Grounding DINO agree, and draw clean review sheets.

A box is kept when one OWLv2 box and one Grounding DINO box overlap (IoU >= --iou) and both are small
(width <= --max-width of the crop). The kept box is the mean of the two boxes.
Agreement raises precision but is still an automatic estimate. The output records it as unreviewed.
Review sheets show each crop once, with only the kept boxes numbered, so a reviewer can mark each box as
camera part, indicator, other part or wrong.
Input:  --proposals RUN/proposals.jsonl (tools.annotation.propose_camera_parts)
        --metadata  mobile-views-v1/metadata.json (image paths)
Output: --out DIR with agreed.jsonl and sheets/*.jpg (private, faces)
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from tools.annotation.propose_camera_parts import iou


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--proposals', required=True)
    parser.add_argument('--metadata', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--iou', type=float, default=.3)
    parser.add_argument('--max-width', type=float, default=.08)
    parser.add_argument('--sheet-images', type=int, default=64)
    args = parser.parse_args()
    paths = {r['sample_id']: r['path'] for r in json.loads(Path(args.metadata).read_text())['rows']}
    by = defaultdict(dict)
    for line in Path(args.proposals).read_text().splitlines():
        r = json.loads(line)
        by[r['sample_id']][r['detector']] = r
    out = Path(args.out)
    (out / 'sheets').mkdir(parents=True, exist_ok=False)
    tiles, rows = [], []
    for n, (sid, d) in enumerate(by.items()):
        o, g = d['owlv2'], d['grounding_dino']
        cw = (o['crop_in_original'][2] - o['crop_in_original'][0]) * o['crop_scale']
        small = lambda b: b['box'][2] - b['box'][0] <= args.max_width * cw
        kept = []
        for a in filter(small, o['boxes']):
            best = max(filter(small, g['boxes']), key=lambda b: iou(a['box'], b['box']), default=None)
            if best and iou(a['box'], best['box']) >= args.iou and all(iou(a['box'], k['crop_box']) < .3 for k in kept):
                kept.append(dict(crop_box=[(x + y) / 2 for x, y in zip(a['box'], best['box'])],
                                 box_in_original=[(x + y) / 2 for x, y in zip(a['box_in_original'], best['box_in_original'])],
                                 owlv2_score=a['score'], grounding_dino_score=best['score']))
        rows.append(dict(sample_id=sid, product_id=o['product_id'], split=o['split'], boxes=kept,
                         truth='automatic estimate (two-detector agreement), not reviewed'))
        if n >= args.sheet_images:
            continue
        cb, f = o['crop_in_original'], o['crop_scale']
        crop = Image.open(paths[sid]).convert('RGB').crop(cb)
        crop = crop.resize((round(crop.size[0] * f), round(crop.size[1] * f)))
        draw = ImageDraw.Draw(crop)
        for i, k in enumerate(kept):
            b = k['crop_box']
            draw.rectangle([b[0] - 4, b[1] - 4, b[2] + 4, b[3] + 4], outline='lime', width=3)
            draw.text((b[0], b[1] - 16), str(i + 1), fill='lime')
        draw.text((6, 6), f'{n:03d} {o["product_id"][:8]}', fill='yellow')
        tiles.append(crop)
    (out / 'agreed.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    W = 600
    for s in range(0, len(tiles), 8):
        part = [t.resize((W, round(t.size[1] * W / t.size[0]))) for t in tiles[s:s + 8]]
        H = max(t.size[1] for t in part)
        sheet = Image.new('RGB', (W * 2, H * 4), 'white')
        for i, t in enumerate(part):
            sheet.paste(t, ((i % 2) * W, (i // 2) * H))
        sheet.save(out / 'sheets' / f'sheet-{s:03d}.jpg', quality=90)
    covered = sum(bool(r['boxes']) for r in rows)
    print(json.dumps(dict(images=len(rows), with_agreed_box=covered, agreed_boxes=sum(len(r['boxes']) for r in rows))))


if __name__ == '__main__':
    main()

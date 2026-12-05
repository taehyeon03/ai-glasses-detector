"""Apply the glasses-structure prior to camera-part boxes: at most two parts, each in the left, right or centre zone.

User idea (2026-12-05): camera glasses carry at most two lens-like parts (a camera and, often, an indicator
light), and they sit at the left end, the right end or the centre bridge of the frame.
The zones come from the automatic YuNet glasses geometry of each image (224-pixel coordinates):
  left   from the outer-left region to the inner third of the left lens
  right  mirror of left
  centre between the two lenses (bridge)
  height from half a frame height above the ROI top to --max-depth of the ROI height below it
         (nose pads sit lower than the bridge and the hinges)
Shape rule (from the 2026-12-05 Claude audit): wrong boxes in the side zones were mostly tall temple
blocks and nose pads, while camera openings are close to square. A box whose height/width is above
--max-tall is dropped. Wide boxes are allowed only in the centre zone (bridge camera modules are wide;
side-zone wide boxes were printed logos).
One box is kept per zone (highest score) and at most --max-parts boxes per image.
The prior is an assumption about products, not a fact: a camera in another place would be lost.
AGENTS.md forbids assuming the camera is always on the outside, so the centre zone is part of the prior.
The score of a box is OWLv2 score x Grounding DINO score x CLIP camera probability.
Rows of ordinary glasses are processed the same way: any box left on them is a false part, which estimates
the noise of the labelling without a human answer.
Input:  --filtered DIR/filtered.jsonl (tools.annotation.filter_camera_parts, keeps 'boxes' and 'dropped')
        --metadata mobile-views-v1/metadata.json
Output: --out DIR/zoned.jsonl and a short summary on stdout
        --sheets DIR (optional) review sheets of the first --sheet-images rows: zones in yellow, parts in green
"""
import argparse
import json
from collections import Counter
from pathlib import Path


def zones(geometry, scale, max_depth):
    g = {k: [v * scale for v in b] for k, b in geometry['regions'].items()}
    roi = [v * scale for v in geometry['roi']]
    ll, lr, ol, orr = g['lens_left'], g['lens_right'], g['outer_left'], g['outer_right']
    lw, rw = ll[2] - ll[0], lr[2] - lr[0]
    h = roi[3] - roi[1]
    top, bottom = roi[1] - .5 * h, roi[1] + max_depth * h
    return dict(left=[ol[0] - .5 * (ol[2] - ol[0]), top, ll[0] + .35 * lw, bottom],
                right=[lr[2] - .35 * rw, top, orr[2] + .5 * (orr[2] - orr[0]), bottom],
                centre=[ll[2] - .2 * lw, top, lr[0] + .2 * rw, bottom])


def zone_of(box, z):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    for name, (x0, y0, x1, y1) in z.items():
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            return name
    return None


def score(b, use_clip):
    s = b['owlv2_score'] * b['grounding_dino_score']
    return s * b['clip_kind_probabilities']['camera'] if use_clip else s


def draw_sheets(rows, rows_by_id, folder, width=600):
    from PIL import Image, ImageDraw
    folder.mkdir(parents=True, exist_ok=False)
    tiles = []
    for n, r in enumerate(rows):
        image = Image.open(rows_by_id[r['sample_id']]['path']).convert('RGB')
        xs = [v for z in r['zones'].values() for v in (z[0], z[2])]
        ys = [v for z in r['zones'].values() for v in (z[1], z[3])]
        pad = .15 * (max(xs) - min(xs))
        c = [max(0, min(xs) - pad), max(0, min(ys) - pad), min(image.size[0], max(xs) + pad), min(image.size[1], max(ys) + pad)]
        crop = image.crop([int(v) for v in c])
        f = width / crop.size[0]
        crop = crop.resize((width, round(crop.size[1] * f)))
        d = ImageDraw.Draw(crop)
        move = lambda b: [(b[0] - c[0]) * f, (b[1] - c[1]) * f, (b[2] - c[0]) * f, (b[3] - c[1]) * f]
        for z in r['zones'].values():
            d.rectangle(move(z), outline='yellow', width=1)
        for p in r['parts']:
            b = move(p['box_in_original'])
            d.rectangle([b[0] - 3, b[1] - 3, b[2] + 3, b[3] + 3], outline='lime', width=3)
        d.text((5, 5), f"{n:03d} label={r['label']}", fill='yellow')
        tiles.append(crop)
    for s in range(0, len(tiles), 12):
        part = tiles[s:s + 12]
        h = max(t.size[1] for t in part)
        sheet = Image.new('RGB', (width * 2, h * 6), 'white')
        for i, t in enumerate(part):
            sheet.paste(t, ((i % 2) * width, (i // 2) * h))
        sheet.save(folder / f'sheet-{s:04d}.jpg', quality=90)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--filtered', required=True)
    parser.add_argument('--metadata', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--max-parts', type=int, default=2)
    parser.add_argument('--max-depth', type=float, default=.55)
    parser.add_argument('--candidates', choices=['clip_kept', 'all_agreed'], default='clip_kept',
                        help='clip_kept: only boxes CLIP read as camera; all_agreed: also boxes CLIP dropped')
    parser.add_argument('--sheets')
    parser.add_argument('--sheet-images', type=int, default=64)
    parser.add_argument('--max-tall', type=float, default=1.3)
    parser.add_argument('--max-wide-side', type=float, default=1.6)
    args = parser.parse_args()
    meta = json.loads(Path(args.metadata).read_text())
    rows_by_id = {r['sample_id']: r for r in meta['rows']}
    scale = 1024 / meta['size']
    out, stats = [], Counter()
    for line in Path(args.filtered).read_text().splitlines():
        r = json.loads(line)
        m = rows_by_id[r['sample_id']]
        z = zones(m['geometry'], scale, args.max_depth)
        candidates = r['boxes'] + (r.get('dropped', []) if args.candidates == 'all_agreed' else [])
        best = {}
        for b in candidates:
            name = zone_of(b['box_in_original'], z)
            x0, y0, x1, y1 = b['box_in_original']
            tall = (y1 - y0) / (x1 - x0)
            if tall > args.max_tall or (name != 'centre' and 1 / tall > args.max_wide_side):
                continue
            if name and (name not in best or score(b, True) > score(best[name], True)):
                best[name] = dict(b, zone=name)
        kept = sorted(best.values(), key=lambda b: -score(b, True))[:args.max_parts]
        label = m['label']
        stats[(label, len(kept))] += 1
        out.append(dict(sample_id=r['sample_id'], product_id=r['product_id'], split=m['split'], label=label,
                        zones=z, parts=kept, truth='automatic estimate (agreement + CLIP + zone prior), not reviewed'))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(''.join(json.dumps(r) + '\n' for r in out))
    by_label = {lab: {n: stats[(lab, n)] for n in range(args.max_parts + 1)} for lab in (0, 1)}
    if args.sheets:
        draw_sheets(out[:args.sheet_images], rows_by_id, Path(args.sheets))
    print(json.dumps(dict(images=len(out), parts_per_image_by_label=by_label), indent=1))


if __name__ == '__main__':
    main()

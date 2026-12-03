"""Render every input frame for view review without model predictions."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    source = Path(args.dataset)
    data = json.loads(source.read_text())
    frames = {f['frame_id']: f for f in data['frames']}
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    index = []
    for page in range((len(data['windows']) + 2) // 3):
        canvas = Image.new('RGB', (1100, 960), '#eeeeee')
        draw = ImageDraw.Draw(canvas)
        for row, window in enumerate(data['windows'][page * 3:page * 3 + 3]):
            number = page * 3 + row
            draw.text((8, row * 320 + 4),
                      f"{number:02d}: {window['case_id']} {window['start']:.1f}-{window['end']:.1f}s",
                      fill='black')
            index.append(dict(number=number, inspection_id=window['inspection_id'],
                              case_id=window['case_id'], start=window['start'],
                              end=window['end'], frames=window['frames']))
            for slot, key in enumerate(window['frames']):
                frame = frames[key]
                with Image.open(source.parent / frame['path']) as raw:
                    image = raw.convert('RGB')
                image.thumbnail((216, 120))
                x = slot % 5 * 220
                y = row * 320 + 26 + slot // 5 * 146
                canvas.paste(image, (x + (216 - image.width) // 2, y))
                draw.text((x + 4, y + 122), f"{frame['media_time']:.1f}s", fill='black')
        canvas.save(output / f'page-{page:02d}.jpg', quality=90)
    (output / 'index.json').write_text(json.dumps(dict(
        model_predictions_shown=False, windows=index), indent=2) + '\n')


if __name__ == '__main__':
    main()

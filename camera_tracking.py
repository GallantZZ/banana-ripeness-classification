from functools import lru_cache
from math import hypot

from PIL import ImageDraw, ImageFont


def _center(box):
    left, top, right, bottom = box
    return (left + right) / 2, (top + bottom) / 2


def _area(box):
    left, top, right, bottom = box
    return (right - left) * (bottom - top)


def _match_metrics(previous, current):
    intersection = (
        max(0.0, min(previous[2], current[2]) - max(previous[0], current[0]))
        * max(0.0, min(previous[3], current[3]) - max(previous[1], current[1]))
    )
    previous_area, current_area = _area(previous), _area(current)
    overlap = intersection / (previous_area + current_area - intersection)
    previous_x, previous_y = _center(previous)
    current_x, current_y = _center(current)
    distance = hypot(current_x - previous_x, current_y - previous_y)
    size_ratio = min(previous_area, current_area) / max(previous_area, current_area)
    return overlap, distance, size_ratio


def _reading_order(boxes, candidates):
    pending = sorted(candidates, key=lambda index: _center(boxes[index])[1])
    while pending:
        row_top = _center(boxes[pending[0]])[1]
        row = [index for index in pending if _center(boxes[index])[1] <= row_top + 0.12]
        yield from sorted(row, key=lambda index: _center(boxes[index])[0])
        pending = pending[len(row):]


def track_bananas(boxes, previous, next_number):
    matches = []
    for number, old_box in previous.items():
        for index, box in enumerate(boxes):
            overlap, distance, size_ratio = _match_metrics(old_box, box)
            if overlap >= 0.2 or (distance <= 0.075 and size_ratio >= 0.65):
                matches.append((-overlap, distance, number, index))

    tracks = {}
    unmatched = set(range(len(boxes)))
    for _, _, number, index in sorted(matches):
        if number not in tracks and index in unmatched:
            tracks[number] = boxes[index]
            unmatched.remove(index)

    for index in _reading_order(boxes, unmatched):
        tracks[next_number] = boxes[index]
        next_number += 1
    return dict(sorted(tracks.items())), next_number


@lru_cache(maxsize=8)
def _label_font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _draw_guide(drawing, width, height, stroke):
    left, right = round(width * 0.16), round(width * 0.84)
    top, bottom = round(height * 0.21), round(height * 0.79)
    length = max(8, round(min(width, height) * 0.065))
    for x, x_direction in ((left, 1), (right, -1)):
        for y, y_direction in ((top, 1), (bottom, -1)):
            corner = ((x + length * x_direction, y), (x, y), (x, y + length * y_direction))
            drawing.line(corner, fill=(31, 30, 22), width=stroke + 2)
            drawing.line(corner, fill=(229, 199, 132), width=stroke)


def _draw_track(drawing, box, number, width, height, stroke, font):
    left, top, right, bottom = box
    outline = (
        max(1, round(left * width)),
        max(1, round(top * height)),
        min(width - 2, round(right * width)),
        min(height - 2, round(bottom * height)),
    )
    if outline[2] <= outline[0] or outline[3] <= outline[1]:
        return
    green = (97, 240, 138)
    ink = (17, 47, 32)
    drawing.rounded_rectangle(outline, radius=8, outline=ink, width=stroke + 2)
    drawing.rounded_rectangle(outline, radius=8, outline=green, width=stroke)

    label = f"Pisang {number}"
    text_box = drawing.textbbox((0, 0), label, font=font)
    padding = max(3, stroke + 1)
    label_width = text_box[2] - text_box[0] + 2 * padding
    label_height = text_box[3] - text_box[1] + 2 * padding
    label_left = max(1, min(outline[0], width - label_width - 1))
    label_top = outline[1] - label_height - 2
    if label_top < 1:
        label_top = outline[1]
    label_bounds = (label_left, label_top, label_left + label_width, label_top + label_height)
    drawing.rounded_rectangle(label_bounds, radius=5, fill=green)
    drawing.text(
        (label_left + padding - text_box[0], label_top + padding - text_box[1]),
        label,
        font=font,
        fill=ink,
    )


def draw_camera_overlay(frame, tracks):
    from av import VideoFrame

    image = frame.to_image()
    width, height = image.size
    stroke = max(2, round(min(width, height) / 160))
    drawing = ImageDraw.Draw(image)
    _draw_guide(drawing, width, height, stroke)
    if tracks:
        font = _label_font(max(12, round(min(width, height) / 27)))
        for number, box in tracks.items():
            _draw_track(drawing, box, number, width, height, stroke, font)

    overlay = VideoFrame.from_image(image)
    overlay.pts = frame.pts
    if frame.time_base is not None:
        overlay.time_base = frame.time_base
    return overlay

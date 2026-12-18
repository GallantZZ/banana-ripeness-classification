from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image


MODEL_PATH = Path(__file__).resolve().parent / "models" / "efficientdet-lite0.tflite"
INPUT_SIZE = (320, 320)
BANANA_CLASS = 51
MIN_SCORE = 0.25


def _same_detection(box, other):
    left, top, right, bottom = box
    other_left, other_top, other_right, other_bottom = other
    overlap_width = max(0.0, min(right, other_right) - max(left, other_left))
    overlap_height = max(0.0, min(bottom, other_bottom) - max(top, other_top))
    overlap = overlap_width * overlap_height
    area = (right - left) * (bottom - top)
    other_area = (other_right - other_left) * (other_bottom - other_top)
    union = area + other_area - overlap
    return overlap >= 0.65 * union or overlap >= 0.85 * min(area, other_area)


class BananaDetector:
    def __init__(self):
        from ai_edge_litert.interpreter import Interpreter

        self._interpreter = Interpreter(model_path=str(MODEL_PATH), num_threads=2)
        self._interpreter.allocate_tensors()
        self._input_index = self._interpreter.get_input_details()[0]["index"]
        self._output_indices = {
            output["name"]: output["index"] for output in self._interpreter.get_output_details()
        }
        self._lock = Lock()

    def detect(self, image):
        resized = image.convert("RGB").resize(INPUT_SIZE, Image.Resampling.BILINEAR)
        pixels = np.asarray(resized, dtype=np.uint8)[None, ...]
        with self._lock:
            self._interpreter.set_tensor(self._input_index, pixels)
            self._interpreter.invoke()
            boxes, classes, scores, count = (
                self._interpreter.get_tensor(self._output_indices[f"StatefulPartitionedCall:{slot}"])[0]
                for slot in (3, 2, 1, 0)
            )

        count = int(count)
        selected = np.flatnonzero((classes[:count] == BANANA_CLASS) & (scores[:count] >= MIN_SCORE))
        selected = selected[np.argsort(-scores[selected])]
        detections = []
        for index in selected:
            top, left, bottom, right = np.clip(boxes[index], 0.0, 1.0)
            if not (left < right and top < bottom):
                continue
            box = tuple(map(float, (left, top, right, bottom)))
            if not any(_same_detection(box, other) for other in detections):
                detections.append(box)
        return tuple(detections)

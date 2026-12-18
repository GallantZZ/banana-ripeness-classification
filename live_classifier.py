from threading import Lock

import numpy as np


class LiveMobileNet:
    def __init__(self, model_path):
        from ai_edge_litert.interpreter import Interpreter

        self._lock = Lock()
        self._interpreter = Interpreter(model_path=str(model_path), num_threads=2)
        self._interpreter.allocate_tensors()
        self._input_index = self._interpreter.get_input_details()[0]["index"]
        self._output_index = self._interpreter.get_output_details()[0]["index"]

    def predict(self, prepared_image):
        image = np.array(prepared_image, dtype=np.float32, copy=True)[None, ...]
        image /= 127.5
        image -= 1.0

        with self._lock:
            self._interpreter.set_tensor(self._input_index, image)
            self._interpreter.invoke()
            scores = self._interpreter.get_tensor(self._output_index)[0]

        if scores.shape != (6,) or not np.all(np.isfinite(scores)):
            raise ValueError("Hasil model tidak sesuai enam kelas")
        return scores

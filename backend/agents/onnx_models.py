import threading
import onnxruntime as ort
import preprocessing

# only one model is in memory at a time, two together dont fit on the 512mb server
# loading one takes under 0.1s so we load it when an agent needs it and free it right after
_turn = threading.Lock()


def run_with_model(path, work, threads=1):
    """loads the onnx file, calls work(session) and frees the model again"""
    # prepacking copies the weights again (about 150MB more for the face swap model) and wasnt faster
    opts = ort.SessionOptions()
    opts.add_session_config_entry("session.disable_prepacking", "1")
    # the cpu arena never gives memory back, turning it off saves about 55 MB
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    with _turn:
        try:
            return work(ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"]))
        finally:
            preprocessing.release_memory()

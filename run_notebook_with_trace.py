import os, sys, io, time, shutil, traceback, uuid
import nbformat
from nbformat.v4 import new_output


class TeeStream(io.TextIOBase):
    def __init__(self, orig_stream, buf_list):
        self.orig = orig_stream
        self.buf = buf_list

    def write(self, s):
        if s:
            self.orig.write(s)
            self.orig.flush()
            self.buf.append(s)
        return len(s)

    def flush(self):
        self.orig.flush()


def main():
    src_nb = os.path.abspath(sys.argv[1])
    out_nb = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else src_nb
    if out_nb != src_nb:
        os.makedirs(os.path.dirname(out_nb), exist_ok=True)
        if not os.path.exists(out_nb):
            shutil.copy2(src_nb, out_nb)

    print(f"Executing notebook (full nbformat trace): {src_nb} -> {out_nb}", flush=True)
    nb = nbformat.read(src_nb, as_version=4)
    for cell in nb.cells:
        if "id" not in cell:
            cell["id"] = uuid.uuid4().hex[:8]

    ns = {"__name__": "__main__", "__file__": out_nb}
    exec_count = 0

    for idx, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        exec_count += 1
        cell["execution_count"] = exec_count
        cell["outputs"] = []
        src = cell["source"]
        t0 = time.time()
        print(f"\n>>> [CELL {idx}] Executing (#{exec_count})...", flush=True)

        out_buf, err_buf = [], []
        orig_out, orig_err = sys.stdout, sys.stderr
        sys.stdout = TeeStream(orig_out, out_buf)
        sys.stderr = TeeStream(orig_err, err_buf)
        try:
            exec(compile(src, f"<cell-{idx}>", "exec"), ns)
        except Exception:
            tb = traceback.format_exc()
            sys.stderr.write(tb)
            cell["outputs"].append(new_output(
                output_type="error",
                ename="ExecutionError",
                evalue="Cell execution failed",
                traceback=tb.splitlines()
            ))
            sys.stdout, sys.stderr = orig_out, orig_err
            if out_buf:
                cell["outputs"].insert(0, new_output("stream", name="stdout", text="".join(out_buf)))
            nbformat.write(nb, out_nb)
            raise
        finally:
            sys.stdout, sys.stderr = orig_out, orig_err

        if out_buf:
            cell["outputs"].append(new_output("stream", name="stdout", text="".join(out_buf)))
        if err_buf:
            cell["outputs"].append(new_output("stream", name="stderr", text="".join(err_buf)))

        nbformat.write(nb, out_nb)
        print(f"<<< [CELL {idx}] Done in {time.time()-t0:.1f}s & trace saved to {out_nb}", flush=True)

    print(f"\nALL CELLS EXECUTED & SAVED WITH FULL OUTPUT TRACES: {out_nb}", flush=True)


if __name__ == "__main__":
    main()

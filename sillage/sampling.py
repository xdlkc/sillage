"""Request scheduling and incremental persistence, independent of model labels."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from queue import SimpleQueue


def run_jobs(execute, jobs, workers, abort):
    """Refill one worker only after the caller has checked the previous result."""
    if workers == 1:
        yield from map(execute, jobs)
        return

    completed = SimpleQueue()
    remaining = iter(jobs)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = 0
        try:
            while True:
                while pending < workers and not abort.is_set():
                    job = next(remaining, None)
                    if job is None:
                        break
                    pool.submit(execute, job).add_done_callback(completed.put)
                    pending += 1
                if not pending:
                    break
                pending -= 1
                yield completed.get().result()
        finally:
            if pending:
                abort.set()
    # execute checks abort before dispatch and returns an unattempted placeholder.
    yield from map(execute, remaining)


def record_results(path, results, fail_fast, abort, progress):
    """Stop dispatch first, then journal each attempted result exactly once."""
    failures = 0
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as journal:
        for (alias, prompt, repeat), result in results:
            record = {"alias": alias, "prompt_id": prompt["id"], "repeat": repeat, **result}
            if record["attempted"]:
                failures = 0 if result["ok"] else failures + 1
                stopping = fail_fast and failures >= fail_fast and not abort.is_set()
                if stopping:
                    abort.set()
                journal.write((json.dumps(record, ensure_ascii=False) + "\n").encode())
                journal.flush()
                os.fsync(journal.fileno())
                if stopping:
                    progress(f"连续失败达到 {fail_fast} 次，停止新请求。未执行样本仍计入计划分母。")
            yield prompt, record

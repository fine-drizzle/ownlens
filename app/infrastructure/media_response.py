"""Keep an acquired resource alive throughout an ASGI response."""
import asyncio

from starlette.concurrency import run_in_threadpool
from starlette.responses import Response


async def _run_leased_worker(prepare, lease, *args, **kwargs):
    """Keep the lease if a cancelled request leaves preparation in a worker."""
    task = asyncio.create_task(run_in_threadpool(prepare, *args, **kwargs))

    def release_after_preparation(finished):
        try:
            if not finished.cancelled():
                finished.exception()  # Observe a failure after request cancellation.
        finally:
            lease.release()

    try:
        response = await asyncio.shield(task)
    except BaseException:
        # Cancelling the request cannot stop an already-running thumbnail
        # writer. Its lease must last until that worker has returned.
        if task.done():
            release_after_preparation(task)
        else:
            task.add_done_callback(release_after_preparation)
        raise
    return response


async def run_leased_operation(operation, lease, *args, **kwargs):
    """Release after a synchronous mutation finishes, including cancellation."""
    result = await _run_leased_worker(operation, lease, *args, **kwargs)
    lease.release()
    return result


async def prepare_leased_response(prepare, lease, *args, **kwargs):
    response = await _run_leased_worker(prepare, lease, *args, **kwargs)
    return LeasedResponse(response, lease)


class LeasedResponse(Response):
    def __init__(self, response: Response, lease):
        super().__init__(status_code=response.status_code,
                         media_type=response.media_type)
        self.raw_headers = response.raw_headers
        self.response = response
        self.lease = lease

    async def __call__(self, scope, receive, send):
        try:
            await self.response(scope, receive, send)
        finally:
            self.lease.release()

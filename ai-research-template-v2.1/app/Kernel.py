import os
import contextlib
from fastapi import FastAPI
from config.setting import env
from contextlib import asynccontextmanager
from routes.mcp import mcp as mcp_server
from config.phoenix import Phoenix
from core.scheduler import SchedulerManager
from core.queue import QueueManager
from config.apm import apm
from config.ratelimit import close_rate_limiter, init_rate_limiter


@asynccontextmanager
async def lifespan(app: FastAPI):
    # os.environ["LANGSMITH_API_KEY"] = env.langsmith_api_key
    # os.environ["LANGSMITH_ENDPOINT"] = env.langsmith_endpoint
    # os.environ["LANGSMITH_TRACING_V2"] = env.langsmith_tracing
    # os.environ["LANGSMITH_PROJECT"] = env.langsmith_project
    # async with contextlib.AsyncExitStack() as stack:
        # await stack.enter_async_context(mcp_server.session_manager.run())
        
    # Phoenix.init()

    QueueManager.init()
    await SchedulerManager.init()
    await init_rate_limiter()

    yield
    await close_rate_limiter()
    await SchedulerManager.close()
    await QueueManager.close() 
    apm.close()

app = FastAPI(lifespan=lifespan)

from fastapi import HTTPException, Request, Response
from fastapi import status
from pyrate_limiter import Duration, Limiter, Rate
from pyrate_limiter.buckets import RedisBucket
import redis.asyncio as redis
from config.setting import env

redis_connection = redis.Redis(
    host=env.REDIS_RATELIMIT_HOST,
    port=env.REDIS_RATELIMIT_PORT,
    db=env.REDIS_RATELIMIT_DB,
    encoding="utf-8",
    decode_responses=True,
)

default_rate_limiter: Limiter | None = None

async def service_name_identifier(request: Request):
    return request.client.host

async def custom_callback(request: Request, response: Response, *args, **kwargs):
    raise HTTPException(
        status.HTTP_429_TOO_MANY_REQUESTS,
        {
            "msg": "Too many requests",
            "data": None
        },
    )


async def init_rate_limiter():
    global default_rate_limiter

    bucket = await RedisBucket.init(
        [Rate(60, Duration.MINUTE)],
        redis_connection,
        "ratelimit:global",
    )
    default_rate_limiter = Limiter(bucket)


async def close_rate_limiter():
    await redis_connection.aclose()


async def rate_limit_dependency(request: Request, response: Response):
    if default_rate_limiter is None:
        return None

    client_host = await service_name_identifier(request)
    try:
        await default_rate_limiter.try_acquire(client_host)
    except Exception:
        await custom_callback(request, response)

# import os
# import importlib
from config.setting import env
from routes.ws import v1 as ws_v1
from routes.api import v1 as api_v1, v2 as api_v2
from routes.mcp import mcp as mcp_server
from app.middleware import CorsMiddleware
from app.middleware import JwtMiddleware
from config.ratelimit import rate_limit_dependency
from fastapi import Depends, Security

# Initialize middleware instances once
cors_middleware = CorsMiddleware()
jwt_middleware = JwtMiddleware()

def setup_routes(app):
    root = [
        Depends(rate_limit_dependency),
        Depends(cors_middleware),
        Depends(jwt_middleware),
    ]
    app.include_router(
        api_v1.router,
        prefix="/api/v1",
        tags=["api_v1"],
        dependencies = root
    )
    app.include_router(
        api_v2.router,
        prefix="/api/v2",
        tags=["api_v2"],
        dependencies = root
    )
    # app.include_router(
    #     ws_v1.router,
    #     prefix="/ws/v1",
    #     tags=["ws_v1"]
    # )

    @app.get("/health-check", dependencies=[Depends(rate_limit_dependency)])
    async def read_health():
        return {"status": "OK"}
    
    @app.get("/debug-cors")
    async def debug_cors():
        """Debug endpoint - no auth needed"""
        return {"message": "CORS is working!"}
        
    @app.get("/", dependencies=[Depends(rate_limit_dependency)])
    async def read_root():
        return {
            "app_env": env.APP_ENV,
            "app_name": env.APP_NAME,
            "app_version": env.APP_VERSION,
        }

    app.mount("/tools", mcp_server.streamable_http_app())

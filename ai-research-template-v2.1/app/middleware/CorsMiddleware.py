
from typing import Annotated, Optional
from config.setting import env
from fastapi import Header, HTTPException, status
from typing_extensions import Annotated

class CorsMiddleware:
    async def __call__(self, origin: Annotated[Optional[str], Header()] = None):
        try:
            allowed_origins_str = env.ALLOWED_ORIGINS.strip()
            
            # Handle wildcard "*" to allow all origins
            if allowed_origins_str == "*":
                return True
            
            # If no origin header (e.g., from Postman desktop client), allow it
            if not origin:
                return True
            
            # Check if origin is in allowed list
            allowed_origins = [o.strip() for o in allowed_origins_str.split(",")]
            if "*" in allowed_origins or origin.strip() in allowed_origins:
                return True
            
            # Origin not allowed
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail= {
                    "msg": f"Not allowed by cors. Origin: {origin}",
                    "data": None,
                    "error": None
                }
            )
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail= {
                        "msg": "Not allowed by cors",
                        "data": None,
                        "error": str(e)
                    },
                    headers={"Authorization": "Bearer"},
                )

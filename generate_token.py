"""
Script untuk generate JWT Token untuk Postman
Gunakan token ini di header Authorization: Bearer <token>
"""

import jwt
import base64
from datetime import datetime, timedelta
from config.setting import env

def generate_jwt_token(hours_valid: int = 24) -> str:
    """
    Generate JWT token yang valid untuk aplikasi
    
    Args:
        hours_valid: Berapa jam token valid (default: 24 jam)
    
    Returns:
        JWT token string
    """
    
    # Decode JWT_HS_SECRET dari Base64
    jwt_secret = base64.b64decode(env.JWT_HS_SECRET)
    
    # Set expiration time
    exp_time = datetime.utcnow() + timedelta(hours=hours_valid)
    
    # Payload yang diperlukan oleh JwtMiddleware
    payload = {
        "exp": int(exp_time.timestamp()),
        "service_name": env.APP_NAME,  # BASE_TEMPLATE
        "deployment_environment": env.APP_ENV,  # local
        "sub": "user@example.com",  # Subject (optional)
        "roles": ["admin"],  # Roles (optional)
    }
    
    # Generate token
    token = jwt.encode(
        payload,
        jwt_secret,
        algorithm="HS256"
    )
    
    return token

if __name__ == "__main__":
    print("=" * 80)
    print("JWT TOKEN GENERATOR")
    print("=" * 80)
    
    # Generate token valid selama 24 jam
    token = generate_jwt_token(hours_valid=24)
    
    print(f"\n✅ Token berhasil dibuat!\n")
    print(f"Token (valid 24 jam):\n")
    print(token)
    
    print(f"\n" + "=" * 80)
    print("CARA MENGGUNAKAN DI POSTMAN:")
    print("=" * 80)
    print("""
1. Buka Postman dan pilih request ke endpoint Anda
   Contoh: POST /api/v1/chatbot

2. Pergi ke tab "Headers"

3. Tambahkan header baru:
   - Key: Authorization
   - Value: Bearer <PASTE_TOKEN_DI_SINI>
   
   Contoh:
   Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...

4. Klik Send

ATAU gunakan tab "Auth" -> pilih "Bearer Token" dan paste token di field.
""")
    
    print("=" * 80)
    print("INFO TOKEN:")
    print("=" * 80)
    
    # Decode untuk info
    decoded = jwt.decode(token, base64.b64decode(env.JWT_HS_SECRET), algorithms=["HS256"])
    print(f"\nPayload:")
    for key, value in decoded.items():
        if key == "exp":
            exp_dt = datetime.fromtimestamp(value)
            print(f"  - {key}: {value} (Expiry: {exp_dt})")
        else:
            print(f"  - {key}: {value}")
    
    print("\n")

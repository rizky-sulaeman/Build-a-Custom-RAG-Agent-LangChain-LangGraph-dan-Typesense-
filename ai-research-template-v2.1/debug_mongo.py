"""
Diagnostik MongoDB Checkpointer
Jalankan: py -3 debug_mongo.py
"""

import asyncio
import sys
import os
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


async def run():
    print("\n" + "="*60)
    print("  MongoDB Checkpointer Diagnostik")
    print("="*60 + "\n")

    # Step 1: Baca config
    print("[1] Baca config dari .env")
    try:
        from config.setting import env
        print(f"    Host      : {env.MONGODB_HOST}")
        print(f"    Port      : {env.MONGODB_PORT}")
        print(f"    Username  : {env.MONGODB_USERNAME}")
        print(f"    DB Name   : {env.MONGODB_DB_NAME}")
        print(f"    Type      : '{env.MONGODB_TYPE}'")
        print(f"    Collection: {env.MONGO_COLLECTION_NAME}")
        print("    OK: Config loaded\n")
    except Exception as e:
        print(f"    ERROR load config: {e}")
        return

    # Step 2: Tes koneksi langsung pakai motor
    print("[2] Tes koneksi MongoDB langsung (motor)")
    client = None
    try:
        from motor.motor_asyncio import AsyncIOMotorClient
        client = AsyncIOMotorClient(
            host=env.MONGODB_HOST,
            port=env.MONGODB_PORT,
            username=env.MONGODB_USERNAME,
            password=env.MONGODB_PASSWORD,
            serverSelectionTimeoutMS=5000,
        )
        await client.admin.command("ping")
        print("    OK: Ping berhasil!")

        db = client[env.MONGODB_DB_NAME]
        collections = await db.list_collection_names()
        print(f"    Collections di '{env.MONGODB_DB_NAME}': {collections}\n")

    except Exception as e:
        print(f"    ERROR: Koneksi gagal: {e}\n")
        print(f"    Cek apakah MongoDB berjalan di port {env.MONGODB_PORT}")
        if client:
            client.close()
        return

    # Step 3: Insert langsung ke checkpoints
    print("[3] Insert test dokumen langsung ke 'checkpoints'")
    try:
        col = db["checkpoints"]
        test_doc = {
            "thread_id": "debug-test-001",
            "checkpoint_id": "debug-cp-001",
            "checkpoint_ns": "",
            "test": True,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        result = await col.insert_one(test_doc)
        print(f"    OK: Insert berhasil, _id = {result.inserted_id}")

        found = await col.find_one({"thread_id": "debug-test-001"})
        if found:
            print("    OK: Verify dokumen ditemukan di 'checkpoints'\n")
        else:
            print("    WARN: Dokumen tidak ditemukan setelah insert!\n")
    except Exception as e:
        print(f"    ERROR insert ke checkpoints: {e}\n")

    # Step 4: Insert ke checkpoint_writes
    print("[4] Insert test dokumen ke 'checkpoint_writes'")
    try:
        col_w = db["checkpoint_writes"]
        test_write = {
            "thread_id": "debug-test-001",
            "checkpoint_id": "debug-cp-001",
            "checkpoint_ns": "",
            "channel": "messages",
            "test": True,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        result_w = await col_w.insert_one(test_write)
        print(f"    OK: Insert berhasil, _id = {result_w.inserted_id}\n")
    except Exception as e:
        print(f"    ERROR insert ke checkpoint_writes: {e}\n")

    # Step 5: Cek MongoDb class (config/mongoDb.py)
    print("[5] Cek MongoDb class dari config/mongoDb.py")
    try:
        from config.mongoDb import MongoDb
        mongo = MongoDb()

        # Coba write via MongoDb class dengan collection param
        await mongo.update_upsert(
            filter={
                "thread_id": "debug-class-001",
                "checkpoint_ns": "",
                "checkpoint_id": "test-class",
            },
            data={
                "thread_id": "debug-class-001",
                "checkpoint_ns": "",
                "checkpoint_id": "test-class",
                "via_class": True,
            },
            collection="checkpoints"
        )
        found2 = await mongo.find_one(
            {"thread_id": "debug-class-001"},
            collection="checkpoints"
        )
        if found2:
            print("    OK: MongoDb class bisa write ke 'checkpoints' via collection param")
            await mongo.delete_many_data({"thread_id": "debug-class-001"}, collection="checkpoints")
        else:
            print("    ERROR: MongoDb class GAGAL write ke 'checkpoints'")
            print("    Kemungkinan _get_collection() tidak override collection dengan benar")
    except Exception as e:
        print(f"    ERROR MongoDb class: {e}")

    # Step 6: Cleanup
    print("\n[6] Cleanup test dokumen")
    try:
        await db["checkpoints"].delete_many({"thread_id": "debug-test-001"})
        await db["checkpoint_writes"].delete_many({"thread_id": "debug-test-001"})
        print("    OK: Cleanup selesai")
    except Exception as e:
        print(f"    WARN Cleanup: {e}")

    print("\n" + "="*60)
    print("Diagnostik selesai.")
    print("="*60 + "\n")
    client.close()


if __name__ == "__main__":
    asyncio.run(run())

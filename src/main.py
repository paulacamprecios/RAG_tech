import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "app:app",  # <--- solo "app", no "src.app"
        host="0.0.0.0",
        port=8000,
        reload=True,
        env_file=".env"
    )

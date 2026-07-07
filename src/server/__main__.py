"""Entry point: `python -m server` or the `call-assistant` console script.

Runs the FastAPI app with uvicorn. Because the app is imported as the
installed `server` package, this works from any working directory — no more
`cd src/server` requirement.
"""

import uvicorn


def main():
    uvicorn.run(
        "server.main:app",
        host="0.0.0.0",
        port=8000,
    )


if __name__ == "__main__":
    main()

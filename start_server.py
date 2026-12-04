"""启动本机电影推荐服务，或复用已在运行的实例。"""

import json
import socket
from urllib.request import urlopen

import uvicorn


HOST = "127.0.0.1"
PORT = 8000


def movie_service_is_running(url):
    """用服务名称和路由确认占用端口的是当前项目。"""
    try:
        with urlopen(f"{url}/openapi.json", timeout=2) as response:
            schema = json.load(response)
    except (OSError, ValueError):
        return False

    if not isinstance(schema, dict):
        return False

    info = schema.get("info")
    paths = schema.get("paths")
    return (
        isinstance(info, dict)
        and info.get("title") == "电影搜索与推荐"
        and isinstance(paths, dict)
        and {"/movies", "/ratings", "/recommendations/personal"}.issubset(paths)
    )


def main(port=PORT):
    url = f"http://{HOST}:{port}"
    # 先绑定端口，再把同一个套接字交给 Uvicorn，避免检查后被抢占。
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)

        try:
            listener.bind((HOST, port))
        except OSError as error:
            if movie_service_is_running(url):
                print(f"电影推荐服务已经运行，请打开 {url}/")
                return
            raise SystemExit(f"无法监听 {url}。请检查端口上的服务。\n{error}") from error

        bound_port = listener.getsockname()[1]
        print(f"正在启动电影推荐服务，地址 http://{HOST}:{bound_port}/", flush=True)
        config = uvicorn.Config("server:app", host=HOST, port=bound_port)
        server = uvicorn.Server(config)
        server.run(sockets=[listener])
        if not server.started:
            raise SystemExit(1)


if __name__ == "__main__":
    main()

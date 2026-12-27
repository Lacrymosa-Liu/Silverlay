"""Console entry point for the standalone Silverlay stdio MCP executable."""
from multiprocessing import freeze_support


if __name__ == "__main__":
    freeze_support()
    from qingying.windows_compat import ensure_native_openmp
    ensure_native_openmp()
    from main import configure_threads
    configure_threads()
    from qingying.mcp_server import main
    main()

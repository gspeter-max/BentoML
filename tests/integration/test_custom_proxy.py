import pytest
import aiohttp
import yarl
from unittest.mock import AsyncMock, patch
from _bentoml_impl.server.proxy import create_proxy_app
from _bentoml_sdk import service

pytestmark = pytest.mark.asyncio

async def test_proxy_app_custom_client():
    from starlette.testclient import TestClient
    
    # 1. User provides custom client with specific headers
    custom_client = aiohttp.ClientSession(
        base_url="http://127.0.5.5:9999",
        headers={"X-Custom-Auth": "secret"}
    )
    
    @service(http={"proxy_host": "127.0.5.5", "proxy_port": 9999})
    class MyCustomService:
        client = custom_client

        def __command__(self):
            return ["echo", "skipped"]

    svc = MyCustomService()
    svc.config = {"endpoints": {"livez": "/health"}, "http": {"proxy_host": "127.0.5.5", "proxy_port": 9999}, "replicate_process": False}
    svc.has_custom_command = lambda: True
    svc.get_custom_command = lambda: ["echo", "skipped"]
    
    mock_context = AsyncMock()
    mock_context.state = {}
    svc.context = mock_context
    
    # 2. Mock the health endpoint and the request so lifespan succeeds
    with patch("aiohttp.ClientSession.get") as mock_get, \
         patch("aiohttp.ClientSession.request") as mock_request, \
         patch("_bentoml_impl.server.proxy.get_current_service") as mock_get_current_service:
        
        mock_get_current_service.return_value = svc
        
        # Mock health check response
        mock_resp = AsyncMock()
        mock_resp.status = 200
        mock_resp.ok = True
        
        # aiohttp.ClientSession.get is usually awaited directly depending on how it's called
        # but mock_get needs to return a coroutine that resolves to mock_resp
        async def async_return_resp(*args, **kwargs):
            return mock_resp
        mock_get.side_effect = async_return_resp

        # Mock proxy response
        mock_proxy_resp = AsyncMock()
        mock_proxy_resp.status = 200
        mock_proxy_resp.headers = {"Content-Type": "text/plain"}
        # Provide async iteration for iter_any()
        async def mock_iter_any():
            yield b"mock OK"
        mock_proxy_resp.content.iter_any = mock_iter_any
        
        # When entering context manager for request
        mock_ctx = AsyncMock()
        mock_ctx.__aenter__.return_value = mock_proxy_resp
        mock_request.return_value = mock_ctx

        # 3. Create the proxy app
        app = create_proxy_app(svc)
        
        # 4. Use TestClient to trigger lifespan and make a request
        with TestClient(app) as test_client:
            response = test_client.post("/predict")
            assert response.status_code == 200
            assert response.text == "mock OK"
            
            # Verify the custom client was used to make the health check request
            mock_get.assert_called()
            # Verify the custom client was used to proxy the POST request
            mock_request.assert_called()
            call_kwargs = mock_request.call_args.kwargs
            
            # Verify the URL was constructed with the correct base_url and path
            assert str(call_kwargs["url"]) == "http://127.0.5.5:9999/predict"
            assert app.state.client is custom_client

    await custom_client.close()

async def test_proxy_app_custom_client_missing_base_url():
    # User provides custom client without base_url
    custom_client_no_url = aiohttp.ClientSession()
    
    @service(http={"proxy_host": "127.0.5.5", "proxy_port": 9999})
    class MyInvalidService:
        client = custom_client_no_url

        def __command__(self):
            return ["echo", "skipped"]

    svc = MyInvalidService()
    svc.config = {"endpoints": {"livez": "/health"}, "http": {"proxy_host": "127.0.5.5", "proxy_port": 9999}, "replicate_process": False}
    svc.has_custom_command = lambda: True
    svc.get_custom_command = lambda: ["echo", "skipped"]
    
    mock_context = AsyncMock()
    mock_context.state = {}
    svc.context = mock_context

    with patch("_bentoml_impl.server.proxy.get_current_service") as mock_get_current_service:
        mock_get_current_service.return_value = svc
        
        # It should immediately raise a ValueError during app creation where the stack enters
        from starlette.testclient import TestClient
        
        app = create_proxy_app(svc)
        with pytest.raises(ValueError, match="Custom aiohttp.ClientSession must have a 'base_url' configured"):
            with TestClient(app) as test_client:
                pass
            
    await custom_client_no_url.close()

"""Isolated release entry: uvicorn azure_release_entry:app --workers 1.

No real SDK session starts without authenticated context AND explicit
LAHDAT_ENABLE_REAL_AZURE=1. Never use historical client credentials.
"""
import server

from listening_server import router as listening_router
server.app.include_router(listening_router)
from azure_integrated_app import AzureIntegratedApp
server.AZURE_PRAYER_ENABLED=True
app=AzureIntegratedApp(server)

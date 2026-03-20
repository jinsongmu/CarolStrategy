#!/bin/bash
kill $(lsof -ti :8501) 2>/dev/null && echo "Server stopped." || echo "No server running on port 8501."

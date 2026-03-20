#!/bin/bash
kill $(lsof -ti :8888) 2>/dev/null && echo "Server stopped." || echo "No server running on port 8888."

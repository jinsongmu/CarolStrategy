#!/bin/bash
kill $(lsof -ti :8888) 2>/dev/null && echo "Stopped existing server." || echo "No server running on port 8888."
sleep 3
nohup streamlit run app.py --server.port 8888 --server.headless true > /tmp/streamlit_carol.log 2>&1 &
echo "Server started on http://localhost:8888 (PID $!)"

#!/bin/bash
nohup streamlit run app.py --server.port 8888 --server.headless true > /tmp/streamlit_carol.log 2>&1 &
echo "Server started on http://localhost:8888 (PID $!)"

# gauge_master
24-678 Project Camera-based Pneumatic Gauge Cluster Camera-Based Vision Recognition, Data Streaming, Service Request Generation

## Dashboard and Jira integration

`dashboard_bridge.py` runs the vision code above (ArUco rectification, `gauge_reader.py`,
`Indicator.py`) and streams the readings to a live Grafana dashboard and to Jira.

```
camera -> dashboard_bridge.py -+-> pipe -> alert_monitor.py -> Jira tickets (~1 s)
                               +-> readings.jsonl -> influx_writer.py -> InfluxDB -> Grafana
```

| File | Role |
| --- | --- |
| `dashboard_bridge.py` | Runs the team's CV, outputs one JSON reading per gauge / light, reconnects the camera |
| `alert_monitor.py` | Opens one Jira ticket per incident, comments on recovery, syncs ticket status |
| `influx_writer.py` | Sends readings to InfluxDB |
| `dashboard/` | Docker setup for InfluxDB + Grafana with the provisioned dashboard |
| `make_dashboard.py` | Regenerates the dashboard (gauge range, limits, light names) |
| `tools/make_panel_video.py` | Simulated ArUco panel video for testing without the camera |

### Setup (once)

```bash
python -m venv .venv && source .venv/bin/activate
pip install opencv-contrib-python numpy      # cv2.aruco is needed
cp jira.env.example jira.env                 # then fill in your Jira details
cd dashboard && docker compose up -d && cd ..
```

### Run (two terminals, both in this folder)

Terminal 1 - data writer:
```bash
source .venv/bin/activate
python influx_writer.py
```

Terminal 2 - camera -> dashboard + Jira (`--source` = camera index; omit to use CAMERA_INDEX):
```bash
source .venv/bin/activate
source jira.env
python dashboard_bridge.py --source 1 --log readings.jsonl | python alert_monitor.py --high 45 --hold 1
```

Dashboard: http://localhost:3000 (add `?kiosk` for full screen).

Test without the camera: `python tools/make_panel_video.py`, then use `--source panel_test.mp4`.

### Limits

The gauges read 0-60 PSI. The alarm limit (`--high 45` for alert_monitor.py) and the dashboard
zones (`python make_dashboard.py --max 60 --warn 40 --alarm 45 --out dashboard/grafana/dashboards/gauge_monitor.json`)
are placeholders - set both to the real limit.

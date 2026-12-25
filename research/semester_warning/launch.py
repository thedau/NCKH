"""Run the semester-only Streamlit demo on the local computer."""
import argparse
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"oulad"))
import bootstrap
from streamlit.web import cli

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--port",type=int,default=8514)
    parser.add_argument("--headless",action="store_true")
    args=parser.parse_args()
    sys.argv=["streamlit","run",str(here/"dashboard.py"),"--global.developmentMode=false",
              "--server.address=127.0.0.1",f"--server.port={args.port}",
              "--browser.serverAddress=127.0.0.1",f"--server.headless={str(args.headless).lower()}",
              "--browser.gatherUsageStats=false"]
    sys.exit(cli.main())

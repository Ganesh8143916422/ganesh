"""
Quick test to see if Streamlit can start
"""
import subprocess
import sys
import time

print("Testing Streamlit...")
print("=" * 50)

try:
    # Start Streamlit
    process = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "dashboard.py", "--server.headless", "true"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    
    # Wait a bit and check output
    time.sleep(5)
    
    if process.poll() is None:
        print("✓ Streamlit process is running!")
        print("✓ Dashboard should be available at http://localhost:8501")
        print("\nPress Ctrl+C to stop...")
        
        # Keep running
        try:
            process.wait()
        except KeyboardInterrupt:
            process.terminate()
            print("\nDashboard stopped.")
    else:
        stdout, stderr = process.communicate()
        print("✗ Streamlit exited with error:")
        print(stderr)
        
except Exception as e:
    print(f"✗ Error: {e}")


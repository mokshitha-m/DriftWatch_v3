# Starts the monitoring service in a new window, then the dashboard in this one.
# Run from the project folder with your virtual environment activated.
$py = (Get-Command python).Source
Start-Process -FilePath $py -ArgumentList "-m", "server", "--port", "8000"
Start-Sleep -Seconds 2
& $py -m streamlit run app.py

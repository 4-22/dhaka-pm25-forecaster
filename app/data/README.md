# Generated app data

Run `python -m src.data.make_app_data` after preparing the local CAMS-BD data to
create the history summaries and measured demo sample. The generated CSV files
are ignored by git so the repository does not contain raw or processed station
readings. Without them, History Explorer shows a clear setup message and the
Forecast page uses its explicitly synthetic demo fallback when live feeds fail.

The workflow-managed `recent_pm25.csv` is published only to the `live-data`
orphan branch, never to the application source branch.

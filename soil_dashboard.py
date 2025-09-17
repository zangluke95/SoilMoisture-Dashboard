import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dash
from dash import dcc, html
from dash.dependencies import Input, Output, State
import numpy as np

# Load the data
df = pd.read_csv('soilmoisture_dataset.csv')
df['datetime'] = pd.to_datetime(df['datetime'])

# --- Safely detect wavelength columns ---
# Assume first 3 columns are: datetime, soil_moisture, soil_temperature
# All remaining columns should be wavelengths (e.g., '400', '410', ...)
wavelength_col_names = []
for col in df.columns[3:]:
    try:
        wl = float(col)  # Test if column name is numeric (wavelength in nm)
        wavelength_col_names.append(col)
    except ValueError:
        print(f"Warning: Skipping non-wavelength column '{col}' (not a number)")

if not wavelength_col_names:
    raise ValueError("No wavelength columns found. Columns after index 2 must be numeric (e.g., '400', '450').")

# Sort by wavelength (optional but recommended)
wavelength_col_names = sorted(wavelength_col_names, key=float)
wavelengths = np.array([float(col) for col in wavelength_col_names])

# Create the Dash app
app = dash.Dash(__name__)
app.title = "Soil Moisture Data Analysis Dashboard"

# Define the layout
app.layout = html.Div([
    html.H1("Soil Moisture Data Analysis Dashboard", style={'textAlign': 'center'}),
    
    # Time range selector
    html.Div([
        html.Label("Select Time Range:", style={'fontWeight': 'bold'}),
        dcc.DatePickerRange(
            id='date-picker-range',
            start_date=df['datetime'].min().date(),
            end_date=df['datetime'].max().date(),
            display_format='YYYY-MM-DD'
        ),
        html.Button(
            'Reset Selection', 
            id='reset-zoom', 
            n_clicks=0, 
            style={'marginLeft': '20px', 'padding': '5px 15px'}
        )
    ], style={'margin': '20px', 'display': 'flex', 'alignItems': 'center', 'gap': '10px'}),
    
    # Main moisture/temperature graph
    dcc.Graph(id='moisture-temp-plot'),
    
    # Spectral plots side by side
    html.Div([
        dcc.Graph(id='spectral-plot', style={'flex': '1', 'minWidth': '300px'}),
        dcc.Graph(id='selected-spectra-plot', style={'flex': '1', 'minWidth': '300px'})
    ], style={'display': 'flex', 'flexDirection': 'row', 'gap': '20px', 'margin': '20px'}),
    
    # Data table
    html.Div([
        html.H3("Selected Data Points", style={'marginTop': '30px'}),
        html.Div(id='data-table')
    ], style={'margin': '0 20px 20px 20px'}),
    
    # Store for clicked data
    dcc.Store(id='clicked-data-store', data={'points': []})
])

# Callback to update all plots and manage selections
@app.callback(
    [Output('moisture-temp-plot', 'figure'),
     Output('spectral-plot', 'figure'),
     Output('selected-spectra-plot', 'figure'),
     Output('clicked-data-store', 'data')],
    [Input('date-picker-range', 'start_date'),
     Input('date-picker-range', 'end_date'),
     Input('reset-zoom', 'n_clicks'),
     Input('moisture-temp-plot', 'clickData')],
    [State('clicked-data-store', 'data')]
)
def update_plots(start_date, end_date, n_clicks, clickData, stored_data):
    # Filter data based on date selection
    start_date = pd.to_datetime(start_date)
    end_date = pd.to_datetime(end_date)
    mask = (df['datetime'] >= start_date) & (df['datetime'] <= end_date)
    filtered_df = df[mask].reset_index(drop=True)

    # === Moisture & Temperature Plot ===
    fig_mt = make_subplots(specs=[[{"secondary_y": True}]])

    # Moisture trace with customdata storing row index
    fig_mt.add_trace(
        go.Scatter(
            x=filtered_df['datetime'],
            y=filtered_df['soil_moisture'],
            name="Soil Moisture",
            line=dict(color='blue', width=2),
            customdata=filtered_df.index,
            hovertemplate="<b>Time</b>: %{x}<br><b>Moisture</b>: %{y:.2f}%<extra></extra>"
        ),
        secondary_y=False,
    )

    # Temperature trace
    fig_mt.add_trace(
        go.Scatter(
            x=filtered_df['datetime'],
            y=filtered_df['soil_temperature'],
            name="Soil Temperature",
            line=dict(color='red', width=2),
            hovertemplate="<b>Time</b>: %{x}<br><b>Temperature</b>: %{y:.2f}°C<extra></extra>"
        ),
        secondary_y=True,
    )

    fig_mt.update_xaxes(title_text="Time")
    fig_mt.update_yaxes(title_text="Soil Moisture (%)", secondary_y=False)
    fig_mt.update_yaxes(title_text="Soil Temperature (°C)", secondary_y=True)
    fig_mt.update_layout(
        title="Soil Moisture and Temperature Over Time",
        hovermode='closest',
        height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=50, l=50, r=50, b=50)
    )

    # === Average Spectral Plot ===
    if len(filtered_df) > 0:
        avg_spectrum = filtered_df[wavelength_col_names].mean(axis=0).values
    else:
        avg_spectrum = np.zeros_like(wavelengths)

    fig_spectral = go.Figure()
    fig_spectral.add_trace(go.Scatter(
        x=wavelengths,
        y=avg_spectrum,
        mode='lines',
        name='Average Spectrum',
        line=dict(color='green', width=2)
    ))

    fig_spectral.update_layout(
        title=f"Average Spectral Response ({len(filtered_df)} samples)",
        xaxis_title="Wavelength (nm)",
        yaxis_title="Reflectance / Intensity",
        height=400,
        margin=dict(t=50, l=50, r=50, b=50)
    )

    # === Handle Reset Button ===
    ctx = dash.callback_context
    if ctx.triggered and ctx.triggered[0]['prop_id'] == 'reset-zoom.n_clicks':
        stored_data = {'points': []}

    # === Handle Clicks ===
    if clickData:
        point = clickData['points'][0]
        if 'customdata' in point:
            row_idx = point['customdata']  # index in filtered_df
            if row_idx < len(filtered_df):
                clicked_row = filtered_df.iloc[row_idx]
                time_str = str(clicked_row['datetime'])

                # Optional: avoid duplicates
                if not any(p['time'] == time_str for p in stored_data['points']):
                    stored_data['points'].append({
                        'time': time_str,
                        'moisture': clicked_row['soil_moisture'],
                        'temperature': clicked_row['soil_temperature'],
                        'spectrum': clicked_row[wavelength_col_names].values.tolist()
                    })

    # === Selected Spectra Plot ===
    fig_selected = go.Figure()

    if stored_data['points']:
        for point in stored_data['points']:
            fig_selected.add_trace(go.Scatter(
                x=wavelengths,
                y=point['spectrum'],
                mode='lines',
                name=f"{point['time']}",
                hovertemplate="<b>Wavelength</b>: %{x} nm<br><b>Intensity</b>: %{y:.4f}<extra></extra>"
            ))
    else:
        # Placeholder to avoid empty plot error
        fig_selected.add_trace(go.Scatter(
            x=[0], y=[0],
            mode='lines',
            visible='legendonly',
            name='No spectra selected'
        ))
        fig_selected.update_layout(title="Click points on top graph to display spectra")

    fig_selected.update_layout(
        title=f"Selected Spectral Responses ({len(stored_data['points'])} selected)",
        xaxis_title="Wavelength (nm)",
        yaxis_title="Reflectance / Intensity",
        height=400,
        showlegend=True,
        legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.02),
        margin=dict(t=50, l=50, r=50, b=50)
    )

    return fig_mt, fig_spectral, fig_selected, stored_data

# Callback to update data table
@app.callback(
    Output('data-table', 'children'),
    Input('clicked-data-store', 'data')
)
def update_table(stored_data):
    if not stored_data['points']:
        return html.P(
            "Click on points in the top graph to add them to this table.",
            style={'color': 'gray', 'fontStyle': 'italic', 'padding': '20px'}
        )

    # Table header
    table_header = [
        html.Thead(html.Tr([
            html.Th("Time", style={'padding': '10px', 'border': '1px solid #ddd', 'backgroundColor': '#f5f5f5'}),
            html.Th("Moisture (%)", style={'padding': '10px', 'border': '1px solid #ddd', 'backgroundColor': '#f5f5f5'}),
            html.Th("Temperature (°C)", style={'padding': '10px', 'border': '1px solid #ddd', 'backgroundColor': '#f5f5f5'})
        ]))
    ]

    # Table rows
    table_rows = []
    for point in stored_data['points']:
        table_rows.append(html.Tr([
            html.Td(point['time'], style={'padding': '10px', 'border': '1px solid #ddd'}),
            html.Td(f"{point['moisture']:.2f}", style={'padding': '10px', 'border': '1px solid #ddd'}),
            html.Td(f"{point['temperature']:.2f}", style={'padding': '10px', 'border': '1px solid #ddd'})
        ]))

    table_body = [html.Tbody(table_rows)]

    return html.Table(
        table_header + table_body,
        style={
            'width': '100%',
            'borderCollapse': 'collapse',
            'marginTop': '10px',
            'boxShadow': '0 0 5px rgba(0,0,0,0.1)',
            'borderRadius': '5px',
            'overflow': 'hidden'
        }
    )

# Run the app
if __name__ == '__main__':
    app.run(debug=True)
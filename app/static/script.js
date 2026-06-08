// Tab switching
function switchTab(tabName) {
    // Hide all tabs
    const tabs = document.querySelectorAll('.tab-content');
    tabs.forEach(tab => tab.classList.remove('active'));
    
    // Remove active class from all buttons
    const buttons = document.querySelectorAll('.tab-button');
    buttons.forEach(btn => btn.classList.remove('active'));
    
    // Show selected tab
    const selectedTab = document.getElementById(tabName);
    if (selectedTab) {
        selectedTab.classList.add('active');
    }
    
    // Mark button as active
    event.target.classList.add('active');
    
    // Load info if info tab
    if (tabName === 'info') {
        loadSystemInfo();
    }
}

// Handle single prediction form
document.getElementById('singleForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    
    const formData = new FormData(e.target);
    const data = Object.fromEntries(formData);
    
    // Convert numeric fields
    data.price = parseFloat(data.price);
    data.rating = parseFloat(data.rating);
    data.review_count = parseInt(data.review_count);
    data.seller_rating = parseFloat(data.seller_rating);
    
    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(data)
        });
        
        const result = await response.json();
        
        if (response.ok && result.success) {
            displaySingleResult(result);
        } else {
            showError(result.error || 'Prediction failed');
        }
    } catch (error) {
        showError('Error: ' + error.message);
    }
});

// Display single prediction result
function displaySingleResult(result) {
    const exp = result.explanation;
    const model = result.model_used;
    
    const predictionLabel = exp.prediction === 'FAKE' ? 'prediction-fake' : 'prediction-genuine';
    const predictionIcon = exp.prediction === 'FAKE' ? '⚠️' : '✅';
    
    let html = `
        <div class="result-card">
            <div class="result-item">
                <span class="result-label">Prediction:</span>
                <span class="result-value ${predictionLabel}">${predictionIcon} ${exp.prediction}</span>
            </div>
            <div class="result-item">
                <span class="result-label">Confidence:</span>
                <span class="result-value">${(exp.confidence * 100).toFixed(2)}%</span>
            </div>
            <div class="result-item">
                <span class="result-label">Risk Level:</span>
                <span class="result-value risk-${exp.risk_level}">${exp.risk_level.toUpperCase()}</span>
            </div>
            <div class="result-item">
                <span class="result-label">Model Used:</span>
                <span class="result-value">${model}</span>
            </div>
            <div class="result-item">
                <span class="result-label">Recommendation:</span>
                <span class="result-value"><strong>${exp.recommendation}</strong></span>
            </div>
    `;
    
    // Add feature importance if available
    if (exp.top_indicators && Object.keys(exp.top_indicators).length > 0) {
        html += `<div class="feature-importance">
            <h4>Top Contributing Features:</h4>`;
        
        const entries = Object.entries(exp.top_indicators);
        const maxValue = Math.max(...entries.map(e => e[1]));
        
        entries.forEach(([feature, value]) => {
            const percentage = (value / maxValue) * 100;
            html += `
                <div class="feature-bar">
                    <div class="feature-name">${feature}</div>
                    <div class="feature-bar-container">
                        <div class="feature-bar-fill" style="width: ${percentage}%"></div>
                    </div>
                    <div class="feature-value">${value.toFixed(4)}</div>
                </div>
            `;
        });
        
        html += `</div>`;
    }
    
    html += `</div>`;
    
    const resultDiv = document.getElementById('singleResult');
    document.getElementById('resultContent').innerHTML = html;
    resultDiv.style.display = 'block';
}

// Handle batch prediction form
document.getElementById('batchForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    
    const formData = new FormData(e.target);
    const button = e.target.querySelector('button');
    const originalText = button.textContent;
    
    button.disabled = true;
    button.innerHTML = '<span class="loading"></span> Processing...';
    
    try {
        const response = await fetch('/batch-predict', {
            method: 'POST',
            body: formData
        });
        
        const result = await response.json();
        
        if (response.ok && result.success) {
            displayBatchResult(result);
        } else {
            showError(result.error || 'Batch prediction failed');
        }
    } catch (error) {
        showError('Error: ' + error.message);
    } finally {
        button.disabled = false;
        button.textContent = originalText;
    }
});

// Display batch prediction results
function displayBatchResult(result) {
    let html = `
        <div class="result-card">
            <div class="result-item">
                <span class="result-label">Total Predictions:</span>
                <span class="result-value">${result.total_predictions}</span>
            </div>
            <div class="result-item">
                <span class="result-label">Genuine Products:</span>
                <span class="result-value prediction-genuine">${result.genuine_count}</span>
            </div>
            <div class="result-item">
                <span class="result-label">Fake Products:</span>
                <span class="result-value prediction-fake">${result.fake_count}</span>
            </div>
            <div class="result-item">
                <span class="result-label">Model Used:</span>
                <span class="result-value">${result.model_used}</span>
            </div>
        </div>
    `;
    
    // Add detailed predictions
    if (result.predictions && result.predictions.length > 0) {
        html += `<div class="result-card">
            <h3>Detailed Results</h3>
            <table style="width: 100%; border-collapse: collapse;">
                <thead>
                    <tr style="background: #f0f0f0;">
                        <th style="padding: 10px; text-align: left;">Row #</th>
                        <th style="padding: 10px; text-align: left;">Prediction</th>
                        <th style="padding: 10px; text-align: left;">Probability</th>
                    </tr>
                </thead>
                <tbody>`;
        
        result.predictions.forEach(pred => {
            if (pred.error) {
                html += `
                    <tr>
                        <td style="padding: 8px;">${pred.row_index}</td>
                        <td colspan="2" style="padding: 8px; color: red;">Error: ${pred.error}</td>
                    </tr>
                `;
            } else {
                const label = pred.label === 'FAKE' ? '⚠️ FAKE' : '✅ GENUINE';
                const color = pred.label === 'FAKE' ? '#dc3545' : '#28a745';
                html += `
                    <tr>
                        <td style="padding: 8px;">${pred.row_index}</td>
                        <td style="padding: 8px; color: ${color};">${label}</td>
                        <td style="padding: 8px;">${(pred.probability * 100).toFixed(2)}%</td>
                    </tr>
                `;
            }
        });
        
        html += `</tbody></table></div>`;
    }
    
    const resultDiv = document.getElementById('batchResult');
    document.getElementById('batchResultContent').innerHTML = html;
    resultDiv.style.display = 'block';
}

// Load system information
async function loadSystemInfo() {
    try {
        const response = await fetch('/model-info');
        const info = await response.json();
        
        let html = `
            <div class="info-box">
                <h3>Model Status</h3>
                <ul>
                    <li><strong>Models Loaded:</strong> ${info.models_loaded}</li>
                    <li><strong>Available Models:</strong> ${info.available_models.join(', ') || 'None'}</li>
                    <li><strong>Preprocessing Ready:</strong> ${info.preprocessing_artifacts_loaded ? 'Yes' : 'No'}</li>
                </ul>
            </div>
            
            <div class="info-box">
                <h3>About This System</h3>
                <p>This system uses advanced machine learning algorithms to detect counterfeit products based on:</p>
                <ul>
                    <li>Product attributes (name, brand, category)</li>
                    <li>Pricing information and anomalies</li>
                    <li>Customer ratings and review patterns</li>
                    <li>Sentiment analysis of customer reviews</li>
                    <li>Seller reputation metrics</li>
                </ul>
            </div>
            
            <div class="info-box">
                <h3>How to Use</h3>
                <ul>
                    <li><strong>Single Prediction:</strong> Enter product details and get instant prediction</li>
                    <li><strong>Batch Prediction:</strong> Upload CSV file with multiple products</li>
                    <li><strong>Risk Assessment:</strong> View confidence scores and risk levels</li>
                </ul>
            </div>
        `;
        
        document.getElementById('systemInfo').innerHTML = html;
    } catch (error) {
        console.error('Error loading system info:', error);
    }
}

// Show error message
function showError(message) {
    alert('❌ ' + message);
}

// Initialize on page load
document.addEventListener('DOMContentLoaded', () => {
    // Load system info on page load
    loadSystemInfo();
});

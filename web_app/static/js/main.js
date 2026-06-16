// Custom JavaScript for Robust UAV Control Streamlit App
// Note: Streamlit runs in a sandboxed iframe, so direct DOM manipulation is limited.
// This file serves as a placeholder for future custom widgets.

console.log("Robust UAV Control App loaded");

// Auto-refresh helper (if needed for real-time updates)
function setupAutoRefresh(intervalMs) {
    setInterval(() => {
        // Trigger Streamlit re-run if needed
        console.log("Auto-refresh tick");
    }, intervalMs);
}

// Keyboard shortcuts
document.addEventListener("keydown", (e) => {
    if (e.key === "r" && e.ctrlKey) {
        e.preventDefault();
        console.log("Refresh requested");
    }
});

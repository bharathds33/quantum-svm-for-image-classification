async function upload() {
    const file = document.getElementById("file").files[0];

    if (!file) {
        alert("Please select a file first");
        return;
    }

    let formData = new FormData();
    formData.append("file", file);

    const res = await fetch("http://127.0.0.1:8000/predict", {
        method: "POST",
        body: formData
    });

    const data = await res.json();

    const resultDiv = document.getElementById("result");
    resultDiv.style.display = "block";

    resultDiv.innerHTML = `
        <h2>${data.label}</h2>
        <p><b>Confidence:</b> ${(data.confidence * 100).toFixed(2)}%</p>
    `;
}
document.addEventListener('DOMContentLoaded', () => {
    const jdForm = document.getElementById('jd-form');
    const resumeForm = document.getElementById('resume-form');
    const resultsSection = document.getElementById('results-section');

    // UI Elements JD
    const jdBtn = jdForm.querySelector('button');
    const jdBtnText = jdBtn.querySelector('.btn-text');
    const jdLoader = document.getElementById('jd-loader');
    const jdMessage = document.getElementById('jd-message');

    // UI Elements Resume
    const resBtn = resumeForm.querySelector('button');
    const resBtnText = resBtn.querySelector('.btn-text');
    const resLoader = document.getElementById('resume-loader');
    const resMessage = document.getElementById('resume-message');

    // Handle JD Upload
    jdForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const role = document.getElementById('jd-role').value;
        const text = document.getElementById('jd-text').value;

        // Loading state
        jdBtn.disabled = true;
        jdBtnText.textContent = "Processing...";
        jdLoader.classList.remove('hidden');
        jdMessage.classList.add('hidden');

        try {
            const response = await fetch('/jd/normalize', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    job_role: role,
                    jd_text: text
                })
            });

            const data = await response.json();

            if (!response.ok) throw new Error(data.detail || "Failed to normalize JD");

            showMessage(jdMessage, `Job "${data.job_role}" successfully normalized!`, 'success');
            
            // Show JD JSON
            const jdJsonContainer = document.getElementById('jd-json-container');
            const jdJsonOutput = document.getElementById('jd-json-output');
            jdJsonOutput.textContent = JSON.stringify(data.normalized_jd, null, 2);
            jdJsonContainer.classList.remove('hidden');
            
        } catch (error) {
            showMessage(jdMessage, error.message, 'error');
        } finally {
            jdBtn.disabled = false;
            jdBtnText.textContent = "Normalize & Save JD";
            jdLoader.classList.add('hidden');
        }
    });

    // Handle Resume Upload & Score
    resumeForm.addEventListener('submit', async (e) => {
        e.preventDefault();

        const role = document.getElementById('resume-role').value;
        const fileInput = document.getElementById('resume-file');
        
        if (fileInput.files.length === 0) return;

        const file = fileInput.files[0];
        const formData = new FormData();
        formData.append('job_role', role);
        formData.append('file', file);

        // Loading state
        resBtn.disabled = true;
        resBtnText.textContent = "Analyzing...";
        resLoader.classList.remove('hidden');
        resMessage.classList.add('hidden');
        resultsSection.classList.add('hidden');

        try {
            const response = await fetch('/resume/upload_and_score', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (!response.ok) throw new Error(data.detail || "Failed to process resume");

            renderResults(data);
            showMessage(resMessage, `Analysis complete!`, 'success');
        } catch (error) {
            showMessage(resMessage, error.message, 'error');
        } finally {
            resBtn.disabled = false;
            resBtnText.textContent = "Analyze Candidate";
            resLoader.classList.add('hidden');
        }
    });

    function showMessage(element, text, type) {
        element.textContent = text;
        element.className = `message ${type}`;
        element.classList.remove('hidden');
    }

    function renderResults(data) {
        resultsSection.classList.remove('hidden');

        // Render Score
        document.getElementById('score-value').textContent = data.final_score;

        // Render Strengths
        const strengthsList = document.getElementById('strengths-list');
        strengthsList.innerHTML = '';
        if (data.strengths && data.strengths.length > 0) {
            data.strengths.forEach(s => {
                const li = document.createElement('li');
                li.textContent = s;
                strengthsList.appendChild(li);
            });
        } else {
            strengthsList.innerHTML = '<li>No specific strengths highlighted.</li>';
        }

        // Render Concerns
        const concernsList = document.getElementById('concerns-list');
        concernsList.innerHTML = '';
        if (data.concerns && data.concerns.length > 0) {
            data.concerns.forEach(c => {
                const li = document.createElement('li');
                li.textContent = c;
                concernsList.appendChild(li);
            });
        } else {
            concernsList.innerHTML = '<li>No specific concerns found.</li>';
        }

        // Render Categories
        const catGrid = document.getElementById('categories-grid');
        catGrid.innerHTML = '';
        
        for (const [key, value] of Object.entries(data.category_scores)) {
            // Ignore strengths and concerns as they are rendered separately
            if (key === 'strengths' || key === 'concerns') continue;

            const score = typeof value === 'object' ? value.score : value;
            const cleanName = key.replace(/_/g, ' ');

            const card = document.createElement('div');
            card.className = 'category-card';
            
            // Determine color based on score
            let color = 'var(--accent)';
            if (score >= 90) color = 'var(--success)';
            else if (score < 70) color = 'var(--danger)';
            else if (score < 80) color = 'var(--warning)';

            card.innerHTML = `
                <div class="cat-name">${cleanName}</div>
                <div class="cat-score" style="color: ${color}">${score}%</div>
            `;
            catGrid.appendChild(card);
        }
        
        // Render Raw JSONs
        if (data.normalized_jd) {
            document.getElementById('res-jd-json-output').textContent = JSON.stringify(data.normalized_jd, null, 2);
        }
        if (data.normalized_resume) {
            document.getElementById('res-resume-json-output').textContent = JSON.stringify(data.normalized_resume, null, 2);
        }
        
        const scoreJsonObj = {
            category_scores: data.category_scores,
            strengths: data.strengths,
            concerns: data.concerns
        };
        document.getElementById('res-score-json-output').textContent = JSON.stringify(scoreJsonObj, null, 2);
        
        // Scroll to results
        resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
});

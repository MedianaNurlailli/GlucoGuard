/* GlucoGuard AI — Shared JavaScript Utilities */

// ============================================================
// Toast Notification System
// ============================================================
function showToast(message, type = 'info', duration = 3500) {
    const existing = document.querySelector('.toast');
    if (existing) existing.remove();

    const icons = {
        success: 'check_circle',
        error: 'error',
        info: 'info'
    };

    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    toast.innerHTML = `<span class="material-symbols-outlined" style="font-size:20px">${icons[type] || 'info'}</span>${message}`;
    document.body.appendChild(toast);

    requestAnimationFrame(() => {
        requestAnimationFrame(() => toast.classList.add('show'));
    });

    setTimeout(() => {
        toast.classList.remove('show');
        setTimeout(() => toast.remove(), 350);
    }, duration);
}

// ============================================================
// Auth Helpers
// ============================================================
function getAuth() {
    const raw = localStorage.getItem('glucoguard_auth');
    if (!raw) return null;
    try { return JSON.parse(raw); }
    catch { return null; }
}

function setAuth(data) {
    localStorage.setItem('glucoguard_auth', JSON.stringify({
        doctor_id: data.doctor_id,
        name: data.name,
        logged_in_at: new Date().toISOString()
    }));
}

function clearAuth() {
    localStorage.removeItem('glucoguard_auth');
}

function requireAuth() {
    const auth = getAuth();
    if (!auth) {
        window.location.href = '/login';
        return null;
    }
    return auth;
}

// ============================================================
// Assessment History (localStorage)
// ============================================================
function saveAssessment(result) {
    const history = getAssessmentHistory();
    history.unshift({
        id: 'A-' + Date.now(),
        ...result,
        saved_at: new Date().toISOString()
    });
    // Keep only last 50 assessments
    if (history.length > 50) history.length = 50;
    localStorage.setItem('glucoguard_history', JSON.stringify(history));
}

function getAssessmentHistory() {
    const raw = localStorage.getItem('glucoguard_history');
    if (!raw) return [];
    try { return JSON.parse(raw); }
    catch { return []; }
}

function getTodayStats() {
    const history = getAssessmentHistory();
    const today = new Date().toDateString();
    const todayItems = history.filter(h => new Date(h.saved_at).toDateString() === today);
    return {
        total: todayItems.length,
        positive: todayItems.filter(h => h.prediction === 'Positive').length,
        negative: todayItems.filter(h => h.prediction === 'Negative').length,
        allTime: history.length
    };
}

// ============================================================
// API Helpers
// ============================================================
async function apiPost(url, body) {
    const res = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body)
    });
    const data = await res.json();
    if (!res.ok) {
        throw new Error(data.error || 'Terjadi kesalahan server');
    }
    return data;
}

async function apiGet(url) {
    const res = await fetch(url);
    const data = await res.json();
    if (!res.ok) {
        throw new Error(data.error || 'Terjadi kesalahan server');
    }
    return data;
}

// ============================================================
// Navigation Helpers
// ============================================================
function updateNavActive(pageName) {
    document.querySelectorAll('[data-nav-link]').forEach(link => {
        const isActive = link.dataset.navLink === pageName;
        if (isActive) {
            link.classList.add('text-primary', 'border-b-2', 'border-primary');
            link.classList.remove('text-on-surface-variant', 'hover:text-primary');
        } else {
            link.classList.remove('text-primary', 'border-b-2', 'border-primary');
            link.classList.add('text-on-surface-variant', 'hover:text-primary');
        }
    });
}

function updateDoctorName() {
    const auth = getAuth();
    if (auth) {
        document.querySelectorAll('[data-doctor-name]').forEach(el => {
            el.textContent = auth.name || 'Dokter';
        });
    }
}

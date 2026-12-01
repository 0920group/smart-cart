// API 與網頁同源。原本寫死 5000，但那只是容器內部的埠，對外發布的是 8090：
// 請求打到宿主機的 5000 直接失敗，就算打得到，登入的 session cookie 也會綁在
// 另一個來源上，換到購物車頁就變回未登入。其他頁面一律用相對路徑，這裡一致。
const API_BASE_URL = "";

let PRODUCT_DATA = {};
let currentMode = 'register';

window.onload = async function() {
    initAuthForms();
    await fetchProducts(); // 載入商品資訊
};

async function fetchProducts() {
    try {
        const res = await fetch(`${API_BASE_URL}/api/products`);
        const products = await res.json();
        products.forEach(p => { PRODUCT_DATA[p.name] = { price: p.price, image: p.image_url || '' }; });
    } catch (e) {
        PRODUCT_DATA = { "真魷味": { price: 30 }, "寶礦力": { price: 25 } };
    }
}

// ── 欄位檢查：錯誤顯示在欄位下方，不跳視窗 ─────────────────────────
// 後端 /api/register 也會檢查手機、密碼、暱稱長度，直接呼叫 API 的也擋得住

const val = id => (document.getElementById(id)?.value || '').trim();

function setError(id, msg) {
    const el = document.getElementById('err-' + id);
    if (el) el.textContent = msg || '';
    const input = document.getElementById(id);
    if (input) input.classList.toggle('invalid', !!msg);
    return !msg;
}

function clearErrors(scope) {
    scope.querySelectorAll('.field-error').forEach(e => { e.textContent = ''; });
    scope.querySelectorAll('.invalid').forEach(e => e.classList.remove('invalid'));
}

const PHONE_RE = /^09\d{8}$/;

function checkStep1() {
    const name = val('reg-name'), phone = val('reg-phone');
    const pw = document.getElementById('reg-password').value;
    const pw2 = document.getElementById('reg-password2').value;
    const ok = [
        setError('reg-name', !name ? '請輸入暱稱' : name.length > 20 ? '暱稱最多 20 個字' : ''),
        setError('reg-phone', !phone ? '請輸入手機號碼' : PHONE_RE.test(phone) ? '' : '手機號碼要是 09 開頭的 10 碼數字'),
        setError('reg-password', pw.length < 6 ? '密碼至少 6 個字元' : ''),
        setError('reg-password2', !pw2 ? '請再輸入一次密碼' : pw2 !== pw ? '兩次輸入的密碼不一樣' : ''),
    ];
    return ok.every(Boolean);
}

function expiryError(v) {
    const m = /^(\d{2})\/(\d{2})$/.exec(v);
    if (!m) return '請輸入 MM/YY，例如 12/27';
    const month = +m[1], year = 2000 + +m[2];
    if (month < 1 || month > 12) return '月份要在 01 到 12 之間';
    const now = new Date();
    if (year < now.getFullYear() || (year === now.getFullYear() && month < now.getMonth() + 1)) {
        return '這張卡已經過期';
    }
    return '';
}

function checkStep2() {
    const parts = ['c1', 'c2', 'c3', 'c4'].map(val);
    const cardOk = parts.every(p => /^\d{4}$/.test(p));
    const ok = [
        setError('card', cardOk ? '' : '卡號要填滿 4 格，每格 4 個數字'),
        setError('card-expiry', expiryError(val('card-expiry'))),
        // 安全碼只檢查格式，不放進送出的資料
        setError('card-cvv', /^\d{3}$/.test(val('card-cvv')) ? '' : '請輸入卡片背面的 3 碼安全碼'),
        setError('reg-consent', document.getElementById('reg-consent').checked ? '' : '請勾選同意後再完成註冊'),
    ];
    ['c1', 'c2', 'c3', 'c4'].forEach(id => document.getElementById(id).classList.toggle('invalid', !cardOk));
    return ok.every(Boolean);
}

function initAuthForms() {
    document.getElementById('step-1')?.addEventListener('submit', e => { e.preventDefault(); nextStep(2); });
    document.getElementById('step-2')?.addEventListener('submit', e => { e.preventDefault(); handleSubmit(); });
    document.getElementById('login-section')?.addEventListener('submit', e => { e.preventDefault(); handleLogin(); });

    // 顯示／隱藏密碼
    document.querySelectorAll('.pw-toggle').forEach(btn => {
        btn.addEventListener('click', () => {
            const input = document.getElementById(btn.dataset.target);
            const show = input.type === 'password';
            input.type = show ? 'text' : 'password';
            btn.setAttribute('aria-label', show ? '隱藏密碼' : '顯示密碼');
            btn.querySelector('i').className = show ? 'fas fa-eye-slash' : 'fas fa-eye';
        });
    });

    // 數字欄位只留數字；卡號填滿 4 碼自動跳下一格
    ['reg-phone', 'login-phone', 'c1', 'c2', 'c3', 'c4', 'card-cvv'].forEach(id => {
        const el = document.getElementById(id);
        el?.addEventListener('input', () => {
            el.value = el.value.replace(/\D/g, '');
            const next = { c1: 'c2', c2: 'c3', c3: 'c4' }[id];
            if (next && el.value.length >= 4) document.getElementById(next).focus();
            if (id === 'card-cvv') return;
            if (/^c\d$/.test(id)) updateCardPreview();
        });
    });

    // 有效日期：只留數字，自動補斜線
    const exp = document.getElementById('card-expiry');
    exp?.addEventListener('input', () => {
        const d = exp.value.replace(/\D/g, '').slice(0, 4);
        exp.value = d.length > 2 ? `${d.slice(0, 2)}/${d.slice(2)}` : d;
        updateCardPreview();
    });

    // 改了就把那一格的錯誤清掉，不用等到再按一次送出
    document.querySelectorAll('input').forEach(el => {
        el.addEventListener('input', () => {
            if (!el.classList.contains('invalid')) return;
            if (/^c\d$/.test(el.id)) {
                setError('card', '');
                ['c1', 'c2', 'c3', 'c4'].forEach(id => document.getElementById(id).classList.remove('invalid'));
            } else {
                setError(el.id, '');
            }
        });
    });
    document.getElementById('reg-consent')?.addEventListener('change', () => setError('reg-consent', ''));
}

// 模式與步驟切換
function switchMode(mode) {
    currentMode = mode;
    const regSection = document.getElementById('register-section');
    const loginSection = document.getElementById('login-section');
    const btnReg = document.getElementById('btn-mode-reg');
    const btnLogin = document.getElementById('btn-mode-login');

    if (mode === 'register') {
        regSection.classList.remove('hidden');
        loginSection.classList.add('hidden');
        btnReg.classList.add('active');
        btnLogin.classList.remove('active');
        nextStep(1);
    } else {
        regSection.classList.add('hidden');
        loginSection.classList.remove('hidden');
        btnLogin.classList.add('active');
        btnReg.classList.remove('active');
    }
}

function nextStep(step) {
    const s1 = document.getElementById('step-1');
    const s2 = document.getElementById('step-2');
    const dot2 = document.getElementById('s2');

    if (step === 2) {
        if (!checkStep1()) return;
        s1.classList.add('hidden'); s2.classList.remove('hidden');
        dot2.classList.add('active');
        updateCardPreview();
        document.getElementById('c1')?.focus();
    } else {
        s2.classList.add('hidden'); s1.classList.remove('hidden');
        dot2.classList.remove('active');
    }
}

function updateCardPreview() {
    // 沒有持卡人姓名欄位了，卡片上顯示第一步填的暱稱
    const name = val('reg-name') || "暱稱";
    const expiry = document.getElementById('card-expiry').value || "MM/YY";
    const c1 = document.getElementById('c1').value || "••••";
    const c4 = document.getElementById('c4').value || "••••";

    document.getElementById('preview-name').innerText = name;
    document.getElementById('preview-expiry').innerText = expiry;
    document.querySelector('.card-num-display').innerText = `${c1} •••• •••• ${c4}`;
}

// 後端回的錯誤：有指出欄位就標在那一格，否則顯示在按鈕上方
function showServerError(data, formErrId, fieldMap) {
    const input = data.field && fieldMap[data.field];
    if (input) {
        if (document.getElementById(input).closest('#step-1')) nextStep(1);
        setError(input, data.message);
    } else {
        setError(formErrId, data.message || '發生錯誤，請再試一次');
    }
}

// 提交註冊
async function handleSubmit() {
    clearErrors(document.getElementById('step-2'));
    if (!checkStep1()) { nextStep(1); return; }
    if (!checkStep2()) return;
    const payload = {
        username: val('reg-name'),
        phone: val('reg-phone'),
        password: document.getElementById('reg-password').value,
        // 模擬卡：只送末四碼（後端本來就只存末四碼）
        card: `xxxx-xxxx-xxxx-${val('c4')}`,
        photos: []
    };

    try {
        const res = await fetch(`${API_BASE_URL}/api/register`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        const data = await res.json();
        if (data.status === 'success') {
            localStorage.setItem('userName', payload.username);
            window.location.href = '/dashboard';
        } else if (res.status === 409) {
            // 手機已註冊：標在手機欄位
            nextStep(1);
            setError('reg-phone', data.message || '此手機號碼已註冊，請直接登入');
        } else {
            showServerError(data, 'register',
                { phone: 'reg-phone', password: 'reg-password', username: 'reg-name' });
        }
    } catch (e) { setError('register', '無法連線至伺服器，請稍後再試'); }
}

// 登入
async function handleLogin() {
    const form = document.getElementById('login-section');
    clearErrors(form);
    const phone = val('login-phone');
    const password = document.getElementById('login-password').value;
    const ok = [
        // 登入不檢查格式：舊帳號有不是 10 碼的，格式不對就讓後端回「帳號或密碼錯誤」
        setError('login-phone', phone ? '' : '請輸入手機號碼'),
        setError('login-password', password ? '' : '請輸入密碼'),
    ];
    if (!ok.every(Boolean)) return;

    try {
        const res = await fetch(`${API_BASE_URL}/api/login`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ phone, password })
        });
        const data = await res.json();
        if (data.status === 'success') {
            localStorage.setItem('userName', data.user?.name || "");
            window.location.href = '/dashboard';
        } else {
            setError('login', data.message || '手機號碼或密碼錯誤');
        }
    } catch (e) { setError('login', '伺服器連線失敗，請稍後再試'); }
}

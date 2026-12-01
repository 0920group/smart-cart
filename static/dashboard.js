document.addEventListener('DOMContentLoaded', () => {
    initDashboard();
    startAIVisualization();
});

async function initDashboard() {
    const stored = localStorage.getItem('userName');
    const userName = (stored && stored !== 'undefined') ? stored : "訪客";
    const nameElem = document.getElementById('user-name');
    if (nameElem) nameElem.innerText = userName;

    // 從伺服器取得卡號末四碼（不放在 localStorage）
    try {
        const res = await fetch('/api/me');
        const me = await res.json();
        const cardElem = document.getElementById('user-card-tag');
        if (cardElem && me.card_last_four) {
            cardElem.innerText = `CARD ${me.card_last_four}`;
        }
    } catch (e) {}

    initWebSocket();
    initAIStream();
    // 顧客若從結帳頁返回，購物車還停在 checking_out，AI 會被擋住。
    // 回到儀表板就解除凍結。
    fetch('/api/checkout/cancel', { method: 'POST' }).catch(() => {});

    renderCart();
}

// 嘗試載入 AI 標註畫面串流（vision 容器發布於 8080）
function explainNote(note, name) {
    switch (note) {
        case 'no_active_cart':
            return `偵測到「${name}」，但尚未登入，商品未加入。30 秒內登入會自動補上，超過請重新放入。`;
        case 'cart_checking_out':
            return `結帳進行中，「${name}」未加入。30 秒內取消結帳會自動補上，超過請重新放入。`;
        case 'unknown_product':
            return `偵測到未登錄的商品，請洽服務人員。`;
        default:
            return note ? `商品未加入（${note}）` : null;
    }
}

function showAiNotice(msg) {
    const el = document.getElementById('ai-notice');
    if (!el) return;
    if (!msg) { el.style.display = 'none'; return; }
    el.innerText = msg;
    el.style.display = 'block';
}

// 斷線自動重連：vision 重啟或網路中斷後不必重新整理網頁。
// 重連時網址要換（?r=N）：同一個網址瀏覽器會拿快取的最後一張，不會真的發請求。
const STREAM_RETRY_MS = 2000;

function initAIStream() {
    const img = document.getElementById('ai-stream');
    if (!img) return;
    const base = `http://${location.hostname}:8080`;
    let retryTimer = null;
    let attempt = 0;
    let online = true;
    let lastCheck = Date.now();

    const hide = () => { img.style.display = 'none'; };
    const connect = () => {
        clearTimeout(retryTimer);
        retryTimer = null;
        img.removeAttribute('src');
        img.src = `${base}/stream${attempt ? `?r=${attempt}` : ''}`;
        attempt += 1;
    };

    img.onload = () => { img.style.display = 'block'; };
    img.onerror = () => {
        hide();
        if (!retryTimer) retryTimer = setTimeout(connect, STREAM_RETRY_MS);
    };
    connect();

    // 串流中途斷掉時瀏覽器不一定觸發 onerror（畫面會停在最後一張），
    // 所以另外定期問伺服器還在不在：斷過再通就重連。
    const check = async () => {
        const now = Date.now();
        // 電腦睡眠或分頁被凍結後醒來：舊連線可能已經死了
        const slept = now - lastCheck > STREAM_RETRY_MS * 10;
        lastCheck = now;
        const abort = new AbortController();
        const timeout = setTimeout(() => abort.abort(), STREAM_RETRY_MS * 2);
        let ok = false;
        try {
            await fetch(`${base}/`, { mode: 'no-cors', cache: 'no-store', signal: abort.signal });
            ok = true;
        } catch (e) {}
        clearTimeout(timeout);
        if (!ok) hide();
        else if (!online || slept) connect();
        online = ok;
        setTimeout(check, STREAM_RETRY_MS);
    };
    setTimeout(check, STREAM_RETRY_MS);
}

function initWebSocket() {
    if (typeof io === 'undefined') return;

    const socket = io();

    // 購物車已由「後端」寫入資料庫，前端收到廣播只負責重繪與顯示
    socket.on('update_cart_ui', (data) => {
        console.log("AI 偵測到商品:", data.product_name, "已入庫:", data.added);

        // 手動加入不是 AI 辨識的結果，不寫進 AI 辨識欄位、紀錄標成「手動」
        const manual = data.note === 'manual';
        const nameDisplay = document.getElementById('ai-product-name');
        const scoreDisplay = document.getElementById('conf-score');
        if (!manual && nameDisplay) nameDisplay.innerText = data.display_name || data.product_name;
        if (!manual && scoreDisplay) scoreDisplay.innerText = data.confidence;

        const rendered = renderCart();
        if (data.added) {
            addLogItem(data.display_name || data.product_name, manual ? 'manual' : 'ai');
            showAiNotice(null);
            // 加入時上方短暫通知＋清單那一列閃一下，多加的商品比較容易被發現
            //
            rendered.then(items => {
                const hit = (items || []).find(it => it.name === data.product_name);
                showToast(`已加入　${data.display_name || data.product_name}` + (hit ? `　$${hit.price ?? ''}` : ''));
                flashCartRow(data.product_name);
            });
        } else {
            // 訊號被後端丟掉時也要說明原因，否則顧客只看到商品名閃過去
            showAiNotice(explainNote(data.note,
                                     data.display_name || data.product_name));
        }
    });

    // 已加入的商品被拿出籃子。不自動扣，問顧客；確認才扣一件（Q6）
    socket.on('possible_removal', (data) => {
        const name = data.display_name || data.product_name;
        showPrompt({
            id: data.event_id,
            key: 'removal:' + data.product_name,
            text: `是否已取出「${name}」？`,
            actions: [
                { label: '確認取出', primary: true, run: async () => {
                    const pid = data.product_id ?? await productIdInCart(data.product_name);
                    if (pid == null) { alert(`購物車內沒有「${name}」`); return; }
                    await removeItem(pid, 'prompt', data.event_id);
                    addLogItem(name, 'removed');
                } },
                { label: '沒有，保留', run: () => {} },
            ],
        });
    });
    socket.on('possible_removal_cancel', (data) => closePrompt(data.event_id));

    // 籃子裡有認不出來的東西。不自動加入；選單預設選系統的猜測，顧客確認或改掉再按加入
    socket.on('unrecognized_item', async (data) => {
        const select = document.createElement('select');
        select.innerHTML = '<option value="">請選擇商品…</option>';
        try {
            const res = await fetch('/api/products');
            (await res.json()).forEach(p => {
                const o = document.createElement('option');
                o.value = p.name; o.textContent = `${p.display_name || p.name}（$${p.price}）`;
                select.appendChild(o);
            });
        } catch (e) { console.error('商品清單載入失敗:', e); }
        // 選單預設選系統的猜測，不對再改（猜測大多是對的，但不是每次）。文字要求顧客確認：顧客不看就按加入時會加到錯的商品。
        // 猜測不在商品清單裡就維持「請選擇」
        const guess = [...select.options].find(o => o.value && o.value === data.top_product_name);
        if (guess) {
            guess.selected = true;
            guess.textContent += '（系統猜測）';
        }
        showPrompt({
            id: data.event_id,
            key: 'unrecognized:' + data.event_id,
            text: guess
                ? '籃子裡有一件商品系統沒有把握，猜測是下方選單的商品。請確認：不對的話改成正確的商品，再按「加入」'
                : '籃子裡有一件商品系統認不出來，請從下方選單選擇後按「加入」',
            body: select,
            actions: [
                { label: '加入', primary: true, keepOpen: () => !select.value, run: async () => {
                    if (!select.value) { alert('請先選擇商品'); return; }
                    const add = async (confirmDuplicate) => (await fetch('/api/add_to_cart', {
                        method: 'POST', headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ product_name: select.value, event_id: data.event_id,
                                               confirm_duplicate: confirmDuplicate }),
                    })).json();
                    let r = await add(false);
                    // 同款剛被自動加入過，可能是同一件，先問顧客
                    if (r.status === 'confirm') {
                        if (!confirm(r.message)) { renderCart(); return; }
                        r = await add(true);
                    }
                    if (r.status !== 'success') alert('加入失敗：' + (r.message || ''));
                    renderCart();
                } },
                { label: '不是商品，忽略', run: () => {} },
            ],
        });
    });
    socket.on('unrecognized_item_cancel', (data) => closePrompt(data.event_id));
}

// ── 需要顧客回答的提示（共用）─────────────────────────────────────
// key 相同的提示不重複疊加：同一件商品連續被拿起來幾次，只留第一個
const openPrompts = new Map();   // event_id → { key, el }

function showPrompt({ id, key, text, body, actions }) {
    const box = document.getElementById('ai-prompts');
    if (!box) return;
    for (const p of openPrompts.values()) {
        if (p.key === key) return;
    }
    const el = document.createElement('div');
    el.className = 'ai-prompt';
    const msg = document.createElement('div');
    msg.innerText = text;
    el.appendChild(msg);
    if (body) { body.style.marginTop = '6px'; el.appendChild(body); }
    const row = document.createElement('div');
    row.className = 'ai-prompt-actions';
    actions.forEach(a => {
        const b = document.createElement('button');
        b.className = a.primary ? 'primary' : 'secondary';
        b.innerText = a.label;
        b.onclick = async () => {
            // keepOpen：還沒選好就按下時，提示留著讓顧客補選
            if (!(a.keepOpen && a.keepOpen())) closePrompt(id);
            try { await a.run(); } catch (e) { console.error('提示動作失敗:', e); }
        };
        row.appendChild(b);
    });
    el.appendChild(row);
    box.appendChild(el);
    openPrompts.set(id, { key, el });
}

function closePrompt(id) {
    const p = openPrompts.get(id);
    if (!p) return;
    p.el.remove();
    openPrompts.delete(id);
}

async function productIdInCart(productName) {
    const res = await fetch('/api/get_cart');
    const items = await res.json();
    const hit = items.find(it => it.name === productName);
    return hit ? hit.product_id : null;
}

function addLogItem(productName, kind = 'ai') {
    const logContainer = document.getElementById('activity-log');
    if (!logContainer) return;

    const placeholder = logContainer.querySelector('.log-placeholder');
    if (placeholder) placeholder.remove();

    const item = document.createElement('div');
    item.className = 'log-item';
    item.innerHTML = {
        removed: `<span class="log-remove">[取出]</span> 已移除 ${productName}`,
        manual:  `<span class="log-manual">[手動]</span> 已加入 ${productName}`,
        ai:      `<span class="log-add">[AI 偵測]</span> 已識別 ${productName}`,
    }[kind];
    logContainer.prepend(item);
}

function startAIVisualization() {
    const canvas = document.getElementById('vector-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    let offset = 0;

    function draw() {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.strokeStyle = '#4dabf7';
        ctx.lineWidth = 2;
        ctx.beginPath();

        for (let x = 0; x < canvas.width; x++) {
            const y = 20 + Math.sin((x + offset) * 0.1) * 8;
            if (x === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
        }

        ctx.stroke();
        offset += 2;
        requestAnimationFrame(draw);
    }
    draw();
}

async function renderCart() {
    try {
        const res = await fetch('/api/get_cart');
        const items = await res.json();
        const tbody = document.getElementById('cart-list-body');
        if (!tbody) return;

        tbody.innerHTML = '';
        let total = 0;
        items.forEach(item => {
            total += item.subtotal;
            tbody.innerHTML += `
                <tr data-name="${item.name}">
                    <td><div class="product-thumb"></div></td>
                    <td>${item.display_name || item.name}</td>
                    <td>${item.quantity}</td>
                    <td class="text-right">$${item.subtotal}
                        <button class="remove-item-btn" title="移除一件"
                                onclick="removeItem(${item.product_id})">&times;</button>
                    </td>
                </tr>`;
        });
        const totalElem = document.getElementById('total-price');
        if (totalElem) totalElem.innerText = total;
        return items;
    } catch (e) {
        console.error("購物車更新失敗:", e);
        return [];
    }
}

// 加入商品的短暫通知（約 3 秒），疊在畫面上方
function showToast(text) {
    let box = document.getElementById('toast-box');
    if (!box) {
        box = document.createElement('div');
        box.id = 'toast-box';
        box.setAttribute('role', 'status');
        box.setAttribute('aria-live', 'polite');
        document.body.appendChild(box);
    }
    const t = document.createElement('div');
    t.className = 'toast';
    t.innerText = text;
    box.appendChild(t);
    setTimeout(() => t.classList.add('leaving'), 2600);
    setTimeout(() => box.removeChild(t), 3000);
}

function flashCartRow(productName) {
    const row = [...document.querySelectorAll('#cart-list-body tr')]
        .find(tr => tr.dataset.name === productName);
    if (!row) return;
    row.classList.remove('row-flash');
    void row.offsetWidth;              // 同一列連續加兩次也要重新閃
    row.classList.add('row-flash');
    row.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
}

// 手動移除一件商品。帶上來源（prompt／manual）和提示的 event_id，後端留紀錄
async function removeItem(productId, source = 'manual', eventId = null) {
    try {
        const res = await fetch('/api/remove_from_cart', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ product_id: productId, source: source, event_id: eventId })
        });
        const data = await res.json();
        if (data.status !== 'success') {
            alert("移除失敗：" + (data.message || ""));
        }
        renderCart();
    } catch (e) {
        console.error("移除商品失敗:", e);
    }
}

// 不購買，離開。購物車還有商品就擋下（B1），請顧客先取出並確認移除
async function exitWithoutPurchase() {
    if (!confirm("確定不購買，離開？")) return;
    try {
        const res = await fetch('/api/exit', { method: 'POST' });
        const data = await res.json();
        if (data.status === 'success') {
            localStorage.removeItem('userName');
            window.location.href = '/';
            return;
        }
        alert(data.message || "無法離開，請洽服務人員");
        renderCart();
    } catch (e) {
        console.error("離開失敗:", e);
    }
}

function goToCheckout() {
    const totalPriceElem = document.getElementById('total-price');
    const total = totalPriceElem ? parseInt(totalPriceElem.innerText) || 0 : 0;
    if (total === 0) {
        alert("購物車內尚無商品！");
        return;
    }
    window.location.href = '/checkout';
}

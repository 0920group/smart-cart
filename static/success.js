document.addEventListener('DOMContentLoaded', () => {
    loadReceiptData();
});

async function loadReceiptData() {
    // 金額從 sessionStorage（由 checkout.js 存入）
    const total = sessionStorage.getItem('cartTotal') || "0";
    const amountElem = document.getElementById('final-amount');
    if (amountElem) amountElem.innerText = total;

    // 會員與卡號從伺服器取得
    try {
        const res = await fetch('/api/me');
        const me = await res.json();
        const userElem = document.getElementById('receipt-user');
        const cardElem = document.getElementById('receipt-card');
        if (userElem) userElem.innerText = me.username || "訪客";
        if (cardElem) cardElem.innerText = `VISA **** ${me.card_last_four || '0000'}`;
    } catch (e) {
        const userElem = document.getElementById('receipt-user');
        if (userElem) userElem.innerText = localStorage.getItem('userName') || "訪客";
    }

    // 交易時間
    const timeElem = document.getElementById('receipt-time');
    if (timeElem) {
        const now = new Date();
        timeElem.innerText = now.toLocaleString('zh-TW', {
            year: 'numeric', month: '2-digit', day: '2-digit',
            hour: '2-digit', minute: '2-digit', hour12: false
        });
    }
}

function finishShopping() {
    sessionStorage.removeItem('cartTotal');
    window.location.href = '/';
}

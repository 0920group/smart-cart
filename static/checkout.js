document.addEventListener('DOMContentLoaded', () => {
    initCheckoutPage();
});

async function initCheckoutPage() {
    const nameElem = document.getElementById('checkout-name');
    const cardElem = document.getElementById('display-card-info');

    try {
        const res = await fetch('/api/me');
        const me = await res.json();
        if (nameElem) nameElem.innerText = me.username || "訪客";
        if (cardElem) cardElem.innerText = `VISA **** ${me.card_last_four || '0000'}`;
    } catch (e) {
        if (nameElem) nameElem.innerText = localStorage.getItem('userName') || "訪客";
    }

    renderCheckoutList();
}

let currentTotal = 0;

async function renderCheckoutList() {
    try {
        // begin 會把購物車凍結成 checking_out，之後 AI 訊號一律被拒。
        // 否則顧客看到金額之後鏡頭再多看到東西，結帳時就會被多扣款。
        const res = await fetch('/api/checkout/begin', { method: 'POST' });
        const data = await res.json();
        if (data.status !== 'success') {
            alert(data.message || '無法進入結帳');
            window.location.href = '/dashboard';
            return;
        }

        const tbody = document.getElementById('checkout-list-body');
        const totalElem = document.getElementById('checkout-total');
        if (!tbody) return;

        tbody.innerHTML = '';
        data.items.forEach(item => {
            tbody.innerHTML += `
                <tr>
                    <td>${item.display_name || item.name}</td>
                    <td class="text-center">${item.quantity}</td>
                    <td class="text-right">$${item.subtotal}</td>
                </tr>`;
        });
        currentTotal = data.total;
        if (totalElem) totalElem.innerText = currentTotal;
        sessionStorage.setItem('cartTotal', currentTotal);
    } catch (e) {
        console.error("載入結帳清單失敗:", e);
    }
}

async function handleConfirmPayment() {
    const payBtn = document.getElementById('btn-pay');
    payBtn.disabled = true;

    const steps = [
        { text: '<i class="fas fa-circle-notch fa-spin"></i> 連線至金融機構...', delay: 900 },
        { text: '<i class="fas fa-circle-notch fa-spin"></i> 驗證持卡人身份...', delay: 900 },
        { text: '<i class="fas fa-circle-notch fa-spin"></i> 等待銀行授權...', delay: 1000 },
    ];

    for (const step of steps) {
        payBtn.innerHTML = step.text;
        await new Promise(r => setTimeout(r, step.delay));
    }

    // 呼叫真實結帳 API（寫入 orders、cart 標記 paid）
    try {
        // 帶上畫面顯示的金額，伺服器端重算不符就退回，不會逕自扣款
        const res = await fetch('/api/checkout', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ expected_total: currentTotal })
        });
        const data = await res.json();
        if (data.status === 'error' && data.code === 'total_changed') {
            alert(`購物車內容已變動，金額由 $${currentTotal} 變為 $${data.total}，請重新確認。`);
            await renderCheckoutList();
            payBtn.disabled = false;
            payBtn.innerHTML = '確認付款';
            return;
        }
        if (data.status === 'success') {
            sessionStorage.setItem('cartTotal', data.total);
            window.location.href = '/checkout_success';
        } else {
            alert("結帳失敗：" + (data.message || "請重試"));
            payBtn.disabled = false;
            payBtn.innerHTML = '確認付款';
        }
    } catch (e) {
        alert("無法連線至伺服器，請重試");
        payBtn.disabled = false;
        payBtn.innerHTML = '確認付款';
    }
}

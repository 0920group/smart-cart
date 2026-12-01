class ProductRepository:
    def __init__(self, db):
        self.db = db

    def create_product(self, name, price, weight_g=None, image_url=None):
        """
        新增一個商品
        """
        self.db.execute(
            """
            INSERT INTO product (name, price, weight_g, image_url)
            VALUES (?, ?, ?, ?)
            """,
            (name, price, weight_g, image_url)
        )

    def get_by_id(self, product_id):
        """
        依商品 ID 取得商品
        """
        rows = self.db.query(
            "SELECT * FROM product WHERE id = ?",
            (product_id,)
        )
        return rows[0] if rows else None

    def get_by_name(self, name):
        """
        依商品名稱取得商品（通常用於後台）
        """
        rows = self.db.query(
            "SELECT * FROM product WHERE name = ?",
            (name,)
        )
        return rows[0] if rows else None

    def list_all(self):
        """
        取得所有商品
        """
        return self.db.query(
            "SELECT * FROM product ORDER BY id"
        )

    def update_price(self, product_id, new_price):
        """
        更新商品價格
        """
        self.db.execute(
            "UPDATE product SET price = ? WHERE id = ?",
            (new_price, product_id)
        )

    def delete(self, product_id):
        """
        刪除商品（實務上通常會改成下架）
        """
        self.db.execute(
            "DELETE FROM product WHERE id = ?",
            (product_id,)
        )

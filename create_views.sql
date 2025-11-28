-- CREATE VIEW orders AS SELECT * FROM Orders;
-- CREATE VIEW order_items AS SELECT * FROM "Order Details";
-- CREATE VIEW products AS SELECT * FROM Products;
-- CREATE VIEW customers AS SELECT * FROM Customers;

-- DROP VIEW IF EXISTS orders;
-- DROP VIEW IF EXISTS order_items;
-- DROP VIEW IF EXISTS products;
-- DROP VIEW IF EXISTS customers;


CREATE VIEW vw_orders AS SELECT * FROM Orders;
CREATE VIEW vw_order_items AS SELECT * FROM "Order Details";
CREATE VIEW vw_products AS SELECT * FROM Products;
CREATE VIEW vw_customers AS SELECT * FROM Customers;

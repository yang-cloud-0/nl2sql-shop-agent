-- 在线查询使用的只读账号：即使只读防护被绕过，数据库层也拒绝写操作
CREATE USER IF NOT EXISTS 'readonly'@'%' IDENTIFIED BY 'readonly123';
GRANT SELECT ON shop_dw.* TO 'readonly'@'%';
FLUSH PRIVILEGES;

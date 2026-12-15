CREATE DATABASE IF NOT EXISTS placement_db;
USE placement_db;

CREATE TABLE IF NOT EXISTS user_prediction (
    student_id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(50),
    branch VARCHAR(20),
    cgpa FLOAT,
    backlog VARCHAR(10),      -- '0' = no backlog, 'ATKT' = has ATKT
    internship INT,
    project INT,
    aptitude INT,
    programming INT,
    communication INT,
    placed VARCHAR(15)        -- 'Placed' or 'Not Placed'
);

SELECT * FROM user_prediction;

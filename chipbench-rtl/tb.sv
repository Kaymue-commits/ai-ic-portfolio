`timescale 1ns/1ps
module tb #(parameter integer MUTATION = 0);
    reg clk = 0;
    reg rst = 0;
    reg en = 0;
    wire [7:0] q;
    reg [9:0] vectors [0:1023];
    reg [7:0] expected;
    integer steps, i;
    always #5 clk = ~clk;
    counter #(.MUTATION(MUTATION)) dut (.clk(clk), .rst(rst), .en(en), .q(q));

    initial begin
        if (!$value$plusargs("STEPS=%d", steps) || steps < 1 || steps > 1024)
            $fatal(1, "Invalid or missing STEPS");
        $readmemh("vectors.hex", vectors, 0, steps-1);
        for (i = 0; i < steps; i = i + 1) begin
            @(negedge clk);
            {rst, en, expected} = vectors[i];
            @(posedge clk);
            #1;
            if (q !== expected) begin
                $display("MISMATCH cycle=%0d expected=%0d observed=%0d", i+1, expected, q);
                $fatal(1, "Scoreboard mismatch");
            end
        end
        $display("PASS steps=%0d", steps);
        $finish;
    end
endmodule

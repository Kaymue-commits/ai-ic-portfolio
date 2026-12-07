// 8-bit synchronous up-counter. MUTATION=0 is the design under test.
module counter #(parameter integer MUTATION = 0) (
    input wire clk,
    input wire rst,
    input wire en,
    output reg [7:0] q
);
    always @(posedge clk) begin
        if (rst && !(MUTATION == 1 && en))
            q <= 8'd0;
        else if (en) begin
            if (MUTATION == 3 && q == 8'hff)
                q <= 8'hff;
            else
                q <= q + 8'd1;
        end else if (MUTATION == 2)
            q <= 8'd0;
    end
endmodule

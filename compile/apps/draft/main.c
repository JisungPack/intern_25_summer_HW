#include <stdio.h>
#include <unistd.h>

#define IN_H 10
#define IN_W 10
#define KERNEL_SIZE 3
#define OUT_H (IN_H - KERNEL_SIZE + 1) 
#define OUT_W (IN_W - KERNEL_SIZE + 1) 
#define IN_SIZE (IN_H * IN_W) 
#define KERNEL_SIZE_TOTAL (KERNEL_SIZE * KERNEL_SIZE) 
#define OUT_SIZE (OUT_H * OUT_W) 
#define STRIDE 1

static inline uint64_t rdcycle()
{
  uint64_t cycle;
  asm volatile ("rdcycle %0" : "=r"(cycle));
  return cycle;
}

static inline uint64_t rdinstret()
{
  uint64_t instret;
  asm volatile ("csrr %0, 0xC02":"=r"(instret)); 
  return instret;

}static inline uint64_t rd_mhpmcounter3() // add
{ 
  uint64_t add;
  asm volatile ("csrr %0, 0xC03":"=r"(add)); 
  return add; 
}
static inline uint64_t rd_mhpmcounter4() // mul
{ 
  uint64_t mul;
  asm volatile ("csrr %0, 0xC04":"=r"(mul)); 
  return mul; 
}
static inline uint64_t rd_mhpmcounter5() // load
{ 
  uint64_t load;
  asm volatile ("csrr %0, 0xC05":"=r"(load)); 
  return load; 
} 
static inline uint64_t rd_mhpmcounter6() // store
{ 
  uint64_t store;
  asm volatile ("csrr %0, 0xC06":"=r"(store)); 
  return store; 
}
static inline uint64_t rd_mhpmcounter7() // branch
{ 
  uint64_t branch;
  asm volatile ("csrr %0, 0xC07":"=r"(branch)); 
  return branch; 
}
static inline uint64_t rd_mhpmcounter8() // taken
{ 
  uint64_t taken;
  asm volatile ("csrr %0, 0xC08":"=r"(taken)); 
  return taken; 
}

static inline uint64_t rd_mhpmcounter9() // misprediction
{ 
  uint64_t misprediction;
  asm volatile ("csrr %0, 0xC09":"=r"(misprediction)); 
  return misprediction; 
}

size_t itoa_custom(char *buffer, int value)
{
    char temp_buffer[12]; 
    int i = 0;
    int is_negative = 0;
    size_t len = 0;

    if (value == 0) {
        buffer[0] = '0';
        buffer[1] = '\0';
        return 1;
    }

    if (value < 0) {
        is_negative = 1;
        value = -value;
    }

    while (value > 0) {
        temp_buffer[i++] = (value % 10) + '0';
        value /= 10;
    }

    if (is_negative) {
        temp_buffer[i++] = '-';
    }

    len = i;
    while (i > 0) {
        buffer[len - i] = temp_buffer[i - 1];
        i--;
    }
    buffer[len] = '\0'; 
    return len;
}

int in[IN_SIZE] = 
{
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0, 1, 1, 1, 1, 1, 1, 1, 1, 0,
  0, 1, 2, 2, 2, 2, 2, 2, 1, 0,
  0, 1, 2, 3, 3, 3, 3, 2, 1, 0,
  0, 1, 2, 3, 4, 4, 3, 2, 1, 0,
  0, 1, 2, 3, 4, 4, 3, 2, 1, 0,
  0, 1, 2, 3, 3, 3, 3, 2, 1, 0,
  0, 1, 2, 2, 2, 2, 2, 2, 1, 0,
  0, 1, 1, 1, 1, 1, 1, 1, 1, 0,
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0
};

int wgt[KERNEL_SIZE_TOTAL] = 
{
  1, 1, 1,
  1, 1, 1,
  1, 1, 1
};

int out[OUT_SIZE] = {0};

void conv2d_test(int bias) 
{
  int h, w, kh, kw;
  int idx = 0;

  for (h = 0; h < OUT_H; h += STRIDE) {
    for (w = 0; w < OUT_W; w += STRIDE) {
      int acc = bias;

      for (kh = 0; kh < KERNEL_SIZE; kh++) {
        for (kw = 0; kw < KERNEL_SIZE; kw++) {
          int in_h = h + kh;
          int in_w = w + kw;
          int in_val = in[in_h * IN_W + in_w];
          int ker_val = wgt[kh * KERNEL_SIZE + kw];
          acc += in_val * ker_val;
        }
      }

      out[idx++] = acc;
    }
  }
}

int main()
{
  int bias = 0;
  char num_buffer[20];
  size_t len;
  
  uint64_t sc   =   rdcycle();
  uint64_t si   =   rdinstret();
  uint64_t sa   =   rd_mhpmcounter3();
  uint64_t sm   =   rd_mhpmcounter4();
  uint64_t sl   =   rd_mhpmcounter5();
  uint64_t ss   =   rd_mhpmcounter6();
  uint64_t sb   =   rd_mhpmcounter7();
  uint64_t sbt  =   rd_mhpmcounter8();
  uint64_t sbm  =   rd_mhpmcounter9();

  conv2d_test(bias);

  uint64_t ec   =   rdcycle();
  uint64_t ei   =   rdinstret();
  uint64_t ea   =   rd_mhpmcounter3();
  uint64_t em   =   rd_mhpmcounter4();
  uint64_t el   =   rd_mhpmcounter5();
  uint64_t es   =   rd_mhpmcounter6();
  uint64_t eb   =   rd_mhpmcounter7();
  uint64_t ebt  =   rd_mhpmcounter8();
  uint64_t ebm  =   rd_mhpmcounter9();

  write(1, "- Cycles: ", 10);
  len = itoa_custom(num_buffer, (int)(ec - sc));
  write(1, num_buffer, len);
  write(1,"\n",1);

  write(1,"\n",1);
  write(1, "- Instruction", 15);
  write(1,"\n",1);
  write(1, "- Total:  ", 10);
  len = itoa_custom(num_buffer, (int)(ei - si));
  write(1, num_buffer, len);

  write(1,"\n",1);
  write(1, "- Add:    ", 10);
  len = itoa_custom(num_buffer, (int)(ea - sa));
  write(1, num_buffer, len);
  write(1,"\n",1);

  write(1, "- Mul:    ", 10);
  len = itoa_custom(num_buffer, (int)(em - sm));
  write(1, num_buffer, len);
  write(1,"\n",1);

  write(1, "- Load:   ", 10);
  len = itoa_custom(num_buffer, (int)(el - sl));
  write(1, num_buffer, len);
  write(1,"\n",1);

  write(1, "- Store:  ", 10);
  len = itoa_custom(num_buffer, (int)(es - ss));
  write(1, num_buffer, len);
  write(1,"\n",1);

  write(1,"\n",1);
  write(1, "- Branch", 10);
  write(1,"\n",1);
  write(1, "- Total:     ", 15);
  len = itoa_custom(num_buffer, (int)(eb - sb));
  write(1, num_buffer, len);
  
  write(1,"\n",1);
  write(1, "- Taken:     ", 15);
  len = itoa_custom(num_buffer, (int)(ebt - sbt));
  write(1, num_buffer, len);
  write(1,"\n",1);
  write(1, "- Not taken: ", 15);
  len = itoa_custom(num_buffer, (int)(eb - sb) - (int)(ebt - sbt));
  write(1, num_buffer, len);
  write(1,"\n",1);

  write(1,"\n",1);
  write(1, "- Hit:       ", 15);
  len = itoa_custom(num_buffer, (int)(eb - sb) - (int)(ebm - sbm));
  write(1, num_buffer, len);
  write(1,"\n",1);
  write(1, "- Miss:      ", 15);
  len = itoa_custom(num_buffer, (int)(ebm - sbm));
  write(1, num_buffer, len);
  write(1,"\n",1);
  return 0;
}